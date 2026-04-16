from cmath import inf
from typing import Dict, Tuple, Optional, List

import torch
from gym import Env, spaces
from gym.spaces.dict import Dict as DictSpace
from gym.spaces.discrete import Discrete
from rl4lms.data_pools.text_generation_pool import Sample
from rl4lms.envs.text_generation.reward import BatchedRewardFunction, RewardFunction
from rl4lms.envs.text_generation.observation import Observation
from transformers import AutoTokenizer
from rl4lms.core_components.sampler import PrioritySampler
import re
import numpy as np
import time
import requests

# from retriever.contriever_retriever import ContrieverRetriever

class TextGenEnv(Env):
    def __init__(
        self,
        tokenizer: AutoTokenizer,
        reward_function: RewardFunction,
        samples: Tuple[List[Sample], float],
        max_episode_length: int = 512,
        priority_scale: float = 0.0,
        max_prompt_length: Optional[int] = None,
        terminate_on_eos: bool = False,
        context_start_token: Optional[int] = None,
        retrieval_cost: float = -0.2,
        retrieval_engine: str = "bing",
        retrieval_reward_function: Optional[RewardFunction] = None,
        prompt_truncation_side: str = "left",
        search_num: int = 1,
        max_retrieval_rounds: int = 2,
    ):
        """
        A generic RL environment to generate textual sequences.
        For eg: text generation, summarization, machine translation, text simplification
        Args:
            tokenizer (AutoTokenizer): pre-trained tokenizer
            reward_function (RewardFunction): reward functiom
            samples (Tuple[List[Sample], float]): list of samples
            max_episode_length (int, optional): Max steps to the model Defaults to 512.
            priority_scale (float, optional): weight for the priority sampler Defaults to 0.0.
            max_prompt_length (Optional[int], optional): maximum prompt length. Defaults to None.
            terminate_on_eos (bool, optional): whether to terminate on EOS. Defaults to False.
            context_start_token (bool, optional): start token for the context (For Encoder-Decoder models! )
            prompt_truncation_side (str): truncation side for prompt text (Defaults to "left")
        """
        self.tokenizer = tokenizer
        self.reward_function = reward_function
        self.max_steps = max_episode_length
        self._max_text_length = (
            max_prompt_length if max_prompt_length else tokenizer.model_max_length
        )
        self._terminate_on_eos = terminate_on_eos
        self._context_start_token = context_start_token
        self._prompt_truncation_side = prompt_truncation_side
        super().__init__()

        # set the observation and action space here
        self._vocab_size = tokenizer.vocab_size
        self.observation_space = DictSpace(
            {
                # we have to provide fixed sized inputs (padded) because sb3 support for DictObsersevation is limited
                # while creating rollout buffers, observations are concatenated for each key
                "prompt_or_input_encoded_pt": spaces.Box(
                    low=0, high=self._vocab_size, shape=(self._max_text_length,)
                ),
                "prompt_or_input_attention_mask_pt": spaces.Box(
                    low=0, high=1, shape=(self._max_text_length,)
                ),
                "context_encoded_pt": spaces.Box(
                    low=0, high=self._vocab_size, shape=(self.max_steps,)
                ),
                "context_attention_mask_pt": spaces.Box(
                    low=0, high=1, shape=(self.max_steps,)
                ),
                "input_encoded_pt": spaces.Box(
                    low=0,
                    high=self._vocab_size,
                    shape=(self._max_text_length + self.max_steps,),
                ),
                "input_attention_mask_pt": spaces.Box(
                    low=0, high=1, shape=(self._max_text_length + self.max_steps,)
                ),
            }
        )
        self.action_space = Discrete(n=self._vocab_size)
        # see https://github.com/huggingface/transformers/issues/4875 : rounding up to nearest power of 2 for better GPU efficiency
        if 'mt5' in self.tokenizer.name_or_path:
            n = 250112
            self.action_space = Discrete(n=n)
        elif 't5' in self.tokenizer.name_or_path:
            n = 32128
            self.action_space = Discrete(n=n)
        self.sampler_for_replaying = PrioritySampler(priority_scale=priority_scale)
        
        print(f"Using total {len(samples)} samples.")
        
        for sample, weight in samples: 
            self.sampler_for_replaying.add(sample, weight)

        # check the tokenizer and add padding tokens
        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token
        self.tokenizer.padding_side = "left"  # TBD: configure this
        self.tokenizer.truncation_side = "left"  # TBD: configure this

        # init tracking variables
        self.__current_sample = None
        self.__current_obs = None
        self.__time_step = None
        self._last_search_query = None

        self.prompt_input_retrieval = (
            "You will be presented with a question. If you know the answer, please respond directly. "
            "If you don't know the answer, use the provided retriever to find the necessary information "
            "and then answer the question based on your observation.\n\n"
            "Question: {input}\n\n"
            "Observation: {search}\n\n"
            "Please format your output as follows:\n\n"
            "1. If you choose to answer the question directly, please use: \"[answer] YOUR_ANSWER\"\n"
            "2. If you choose to use the provided retriever, please use: \"[search] YOUR_SEARCH_QUERY\"\n\n"
            "Please output:\n"
        )
        self.promt_input_answer = (
            "You will be presented with a question and an observation of relative context. "
            "please respond directly.\n\n"
            "Question: {input}\n\n"
            "Observation: {search}\n\n"
            "Please format your output as follows:\n\n"
            "1.please use: \"[answer] YOUR_ANSWER\"\n\n"
            "Please output:\n"
        )
        self.retrieval_cost = retrieval_cost
        self.retrieval_reward_function = retrieval_reward_function
        self.retrieval_engine = retrieval_engine
        self._load_retrieval_engine(self.retrieval_engine, search_num)
        self.search_num = search_num
        self.retrieval_step = 0
        self.max_retrieval_rounds = max_retrieval_rounds

    
    def _load_retrieval_engine(self, engine, search_num):
        print(f"***** Set Retriever to {engine} *****")
        if engine == "bing":
            self.search_fn = self.bing_search
        elif engine == "contriever":
            # 使用API调用一个独立的检索器服务以节省内存
            self.search_fn = self._api_research()
        else:
            raise NotImplementedError
        
        print(f"Search fn: {self.search_fn}")
        
    def _api_research(self):
        """
        返回一个通过调用检索器API服务来进行检索的函数。
        这避免了在训练进程中加载大型检索器模型。
        """
        API_URL = "http://localhost:5000/retrieve"  # 检索器服务的URL
        def search(query: str):
            start_time = time.time()
            try:
                payload = {"query": query, "k": self.search_num}
                response = requests.post(API_URL, json=payload, timeout=100)
                response.raise_for_status()  # 如果状态码是4xx或5xx，则抛出异常
                data = response.json()
                docs = data.get("results", [])
                docs = sorted(docs, key=lambda x: x['score'], reverse=False)
                # def truncate_passage(text, max_tokens=256):
                #     ids = self.tokenizer(text, truncation=False).input_ids
                #     ids = ids[:max_tokens]
                #     return self.tokenizer.decode(ids, skip_special_tokens=True)

                # truncated_docs = [truncate_passage(doc['text']) for doc in docs]
                docs = [doc['text'].strip() for doc in docs]
                obs = "\n".join(docs)
                return obs, time.time() - start_time
            except requests.exceptions.RequestException as e:
                print(f"Error calling retriever API at {API_URL}: {e}")
                return "", time.time() - start_time
        return search

    def bing_search(self, topic):
        
        k = self.search_num
        URL_BING = "https://www.bingapis.com/api/v7/search?q={query}&appid=yourapi&count="

        url_bing = URL_BING.format(query=topic) + str(k)
        old_time = time.time()
        response = requests.get(url_bing, timeout=3)
        response_json = response.json()

        search_time = time.time() - old_time
        res_text = []
        web_pages = response_json.get('webPages', {}).get('value', [])
        for page  in web_pages:
            try:
                single_data = page['name'] + ": " + page['snippet']
                
                res_text.append(single_data)
                try:
                    for link in page.get('deepLinks', []):
                        single_data = link['name'] + ": " + link['snippet']
                        res_text.append(single_data)
                except:
                    pass
            except:
                pass
        obs= " ".join(res_text)

        return obs, search_time

    def step_origin(self, action: int) -> Tuple[Dict[str, torch.tensor], int, bool, dict]:
        self.__time_step += 1

        # previous obs
        previous_obs = self.__current_obs

        # just update the context tensor and gets the new observation
        self.__current_obs = self.__current_obs.update(action, self.tokenizer)

        # decide if the episode is finished or not
        predicted_for_search = self.__current_obs.context_text.replace(self.tokenizer.pad_token, "").strip()
        predicted_lower_for_search = predicted_for_search.lower()
        search_triggered = "[search]" in predicted_lower_for_search
        # trigger on [search] once we have a minimally non-empty query
        if search_triggered:
            idx = predicted_lower_for_search.index("[search]") + len("[search]")
            search_tail = predicted_for_search[idx:].strip()
            if len(search_tail) < 6:
                search_triggered = False
        done = search_triggered or (
            action == self.tokenizer.eos_token_id and self._terminate_on_eos
        ) or (self.__time_step == self.max_steps)

        # compute reward
        if not isinstance(self.reward_function, BatchedRewardFunction):
            reward = (
                None
                if self.reward_function is None
                else self.reward_function(
                    previous_obs,
                    action,
                    self.__current_obs,
                    done,
                    self.__current_obs.meta_info,
                )
            )
        else:
            reward = -inf  # will be overridden later

        # populate additional info
        info = {
            "output": self.__current_obs.context_text,
            "action_history": self.__current_obs.action_history,
            "reference_text": self.__current_obs.target_or_reference_texts,
            "prompt_text": self.__current_obs.prompt_or_input_text,
            "prev_output": previous_obs.context_text,
            "meta_info": previous_obs.meta_info,
        }

        return self.__current_obs.to_dict(), reward, done, info

    def matchv3(self, input_str):
        pattern = r"Question:\s*(.*?)\s*Please format"
        match = re.search(pattern, input_str, re.DOTALL)

        if match:
            extracted_content = match.group(1).strip()
        else:
            extracted_content = ""

            
        return extracted_content
        
    def matchv4(self, input_str):
        pattern = r"Question:\s*(.*?)\s*Observation:"
        match = re.search(pattern, input_str, re.DOTALL)

        if match:
            extracted_content = match.group(1).strip()
        else:
            extracted_content = ""

        
        return extracted_content

    def get_first_word_and_remaining(self, sentence):
        parts = sentence.split(maxsplit=1)
        first_word = parts[0]
        remaining_sentence = parts[1] if len(parts) > 1 else ""
        return first_word, remaining_sentence.strip()

    
    def step(self, action: int) -> Tuple[Dict[str, torch.tensor], int, bool, dict]:
        def _to_scalar(val):
            if isinstance(val, torch.Tensor):
                return val.item()
            try:
                return float(val)
            except (TypeError, ValueError):
                if hasattr(val, "item"):
                    return val.item()
                return float(np.asarray(val).reshape(-1)[0])

        try:
            action_int = int(action)
        except Exception:
            action_int = action
        if action is None or (isinstance(action_int, int) and action_int < 0):
            info = {
                "output": self.__current_obs.context_text,
                "action_history": self.__current_obs.action_history,
                "reference_text": self.__current_obs.target_or_reference_texts,
                "prompt_text": self.__current_obs.prompt_or_input_text,
                "prev_output": self.__current_obs.context_text,
                "meta_info": self.__current_obs.meta_info,
            }
            return self.__current_obs.to_dict(), 0.0, False, info
        self.__time_step += 1

        # previous obs
        previous_obs = self.__current_obs

        # just update the context tensor and gets the new observation
        self.__current_obs = self.__current_obs.update(action, self.tokenizer)

        # decide if the episode is finished or not
        done_on_eos = action == self.tokenizer.eos_token_id and self._terminate_on_eos
        done_on_max_steps = self.__time_step == self.max_steps
        done = done_on_eos or done_on_max_steps
        if done:
            done_reasons = []
            if done_on_eos:
                done_reasons.append("eos")
            if done_on_max_steps:
                done_reasons.append("max_steps")
            done_reason = "+".join(done_reasons) if done_reasons else "unknown"
            # predicted = self.__current_obs.context_text.replace("[PAD]", "").strip()
            predicted = self.__current_obs.context_text.replace(self.tokenizer.pad_token, "").strip()    

            # print(f"fyb --- input question: {self.__current_obs.prompt_or_input_text} \n")
            print(
                f"[log] ***** fyb --- generated sentences: {predicted} "
                f"(time_step={self.__time_step}/{self.max_steps} reason={done_reason})\n"
            )
            # print(f"***** fyb --- generated repr: {predicted!r}")
            # print("predicted sentence is: ", predicted)
            predicted_lower = predicted.lower()
            if "[answer]" in predicted_lower:
                answer_query = "[answer]"
                idx = predicted_lower.index("[answer]") + len("[answer]")
                remaining_sentence = predicted[idx:].strip()
            elif "[search]" in predicted_lower:
                answer_query = "[search]"
                idx = predicted_lower.index("[search]") + len("[search]")
                remaining_sentence = predicted[idx:].strip()
            else:
                answer_query = ""
                remaining_sentence = ""
                print("[error] ***** predict format error")

            if answer_query == "[answer]":

                self.__current_obs.context_text = remaining_sentence
                reward = (
                    None
                    if self.reward_function is None
                    else self.reward_function(
                        previous_obs,
                        action,
                        self.__current_obs,
                        done,
                        self.__current_obs.meta_info, 
                    )
                )
                answer_done = True


            elif answer_query == "[search]":
                answer_done = False
                def _normalize_query(q: str) -> str:
                    return " ".join(q.strip().lower().split())

                normalized_query = _normalize_query(remaining_sentence)
                repeat_query = (
                    self._last_search_query is not None
                    and normalized_query == self._last_search_query
                )

                if repeat_query:
                    print("Repeated search query detected, enforce answer next.")
                    retrieve_text = ""
                    reward = -0.3
                elif self.retrieval_step >= self.max_retrieval_rounds:
                    print("Maximum retrieval rounds reached, enforce the next round to answer the question.")
                    answer_done = True
                    reward = -0.5
                    
                    

                else:
                    # retrieve_text, search_time = self.bing_search(remaining_sentence)
                    try:
                        # retrieve_text, _ = self.bing_search(remaining_sentence)
                        retrieve_text, _ = self.search_fn(remaining_sentence)
                        self.retrieval_step += 1
                    except:
                        retrieve_text = ""
                        search_time = 0
                        print(remaining_sentence + "could not be searched")
                    
                    # reward = self.retrieval_cost
                    reward = (
                        self.retrieval_cost
                        if self.retrieval_reward_function is None
                        else self.retrieval_reward_function(
                            remaining_sentence,
                            retrieve_text,
                            self.__current_sample,
                            # self.retrieval_cost,
                            self.retrieval_step,
                        )
                    )
                    self._last_search_query = normalized_query
                    
                if not answer_done:
                    if "Observation:" in self.__current_obs.prompt_or_input_text:
                        observation_history = extract_previous_observation(
                            self.__current_obs.prompt_or_input_text
                        )
                        if repeat_query:
                            new_observation = observation_history
                        else:
                            new_observation = observation_history + "\n" + retrieve_text
                        match_fn = self.matchv4
                    else:
                        match_fn = self.matchv3
                        new_observation = "" if repeat_query else retrieve_text

                    if repeat_query or self.retrieval_step == self.max_retrieval_rounds:
                        # print("***** fyb --- last retrieval round")
                        prompt_template = self.promt_input_answer
                    else:
                        prompt_template = self.prompt_input_retrieval

                    input_text = match_fn(self.__current_obs.prompt_or_input_text)
                    base_prompt = prompt_template.format(input=input_text, search="")
                    base_ids = self.tokenizer(
                        base_prompt, return_tensors="pt", truncation=False
                    ).input_ids[0]
                    available = max(self._max_text_length - base_ids.numel(), 0)
                    if available == 0:
                        truncated_observation = ""
                    else:
                        obs_ids = self.tokenizer(
                            new_observation, return_tensors="pt", truncation=False
                        ).input_ids[0]
                        if obs_ids.numel() > available:
                            print("***** fyb --- observations too long and has been truncated.")
                            obs_ids = obs_ids[-available:]
                        truncated_observation = self.tokenizer.decode(
                            obs_ids, skip_special_tokens=True
                        )
                        
                    # print(f"[log] ****** fyb ---- retrieved texts: {truncated_observation}")
                    
                    sample = Sample(
                        id=f"retrieval_{self.__time_step}",
                        prompt_or_input_text=prompt_template.format(
                            input=input_text, search=truncated_observation
                        ),
                        references=[self.__current_obs.target_or_reference_texts[0]],
                        meta_data=self.__current_sample.meta_data,
                    )
                    action_history = self.__current_obs.action_history
                    self.__current_obs = self.reset_retrieval(sample)
                    self.__current_obs.action_history = action_history

                    answer_done = False

            else:
                answer_done = True
                reward = -1 

            print("[log] ***** reward is: ", reward)
            
        else:
            answer_done = False
            reward = 0 

        # populate additional info
        info = {
            "output": self.__current_obs.context_text,
            "action_history": self.__current_obs.action_history,
            "reference_text": self.__current_obs.target_or_reference_texts,
            "prompt_text": self.__current_obs.prompt_or_input_text,
            "prev_output": previous_obs.context_text,
            "meta_info": previous_obs.meta_info,
        }
        
        reward = _to_scalar(reward)
        return self.__current_obs.to_dict(), reward, bool(answer_done), info


    def reset(self, sample: Sample = None) -> Dict[str, torch.tensor]:
        """
        Resets the environment and starts a new episode
        """
        # gets a new sample if not provided
        if sample is None:
            sample = self.sampler_for_replaying.sample(size=1)[0]

        self.__current_sample = sample

        # init the observation
        self.__current_obs = Observation.init_from_sample(
            sample,
            self.tokenizer,
            self._max_text_length,
            self.max_steps,
            self._prompt_truncation_side,
            self._context_start_token,
            sample.meta_data,
        )
        
        # print(f"fyb --- current obs: {self.__current_obs} \n")
        
        # start the time step counter
        self.__time_step = 0

        self.retrieval_step = 0
        self._last_search_query = None
        dict_observation = self.__current_obs.to_dict()
        return dict_observation

    def reset_retrieval(self, sample: Sample = None) -> Dict[str, torch.tensor]:
        """
        Resets the environment and starts a new episode
        """
        # gets a new sample if not provided
        if sample is None:
            sample = self.sampler_for_replaying.sample(size=1)[0]

        self.__current_sample = sample

        # init the observation
        self.__current_obs = Observation.init_from_sample(
            sample,
            self.tokenizer,
            self._max_text_length,
            self.max_steps,
            self._prompt_truncation_side,
            self._context_start_token,
            sample.meta_data, 
        )

        # start the time step counter
        self.__time_step = 0

        dict_observation = self.__current_obs
        return dict_observation

    def render(self):
        pass

    def close(self):
        pass

    def add_sample(self, sample: Sample, weight: int = 1.0):
        self.sampler_for_replaying.add(sample, weight)

def extract_previous_observation(prompt_text):
    match = re.search(r"Observation:\s*(.*?)\n\n\s*Please format your output as follows:", prompt_text, re.DOTALL)
    if match:
        return match.group(1).strip()
    return ""
