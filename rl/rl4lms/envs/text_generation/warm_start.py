import os
from typing import Any, Dict

import torch

from rl4lms.envs.text_generation.logging_utils import Tracker
from rl4lms.envs.text_generation.policy.base_policy import LMActorCriticPolicy

from peft import get_peft_model_state_dict, set_peft_model_state_dict

################## Policy Warm Start Mixins#######################################


class ActorOnlyWarmStartMixin:
    def _move_optimizer_state_to_param_device(self):
        for group in self.optimizer.param_groups:
            for param in group.get("params", []):
                state = self.optimizer.state.get(param)
                if not state:
                    continue
                for key, value in state.items():
                    if torch.is_tensor(value):
                        target_dtype = (
                            param.dtype if value.is_floating_point() else value.dtype
                        )
                        state[key] = value.to(device=param.device, dtype=target_dtype)
                    elif isinstance(value, dict):
                        # Handle nested dictionaries (e.g., for step tracking in some optimizers)
                        for k, v in value.items():
                            if torch.is_tensor(v):
                                target_dtype = (
                                    param.dtype if v.is_floating_point() else v.dtype
                                )
                                value[k] = v.to(device=param.device, dtype=target_dtype)

    def get_state_dict(self) -> Dict[str, Any]:
        state_dict = {
            "policy_model": self._policy_model.state_dict(),
            "optimizer": self.optimizer.state_dict()
        }
        return state_dict

    def load_from_dict(self, state_dict: dict = None):
        if state_dict is not None:
            self._policy_model.load_state_dict(state_dict["policy_model"])
            self.optimizer.load_state_dict(state_dict["optimizer"])
            self._move_optimizer_state_to_param_device()


class ActorCriticWarmStartMixin:
    def _move_optimizer_state_to_param_device(self):
        for group in self.optimizer.param_groups:
            for param in group.get("params", []):
                state = self.optimizer.state.get(param)
                if not state:
                    continue
                for key, value in state.items():
                    if torch.is_tensor(value):
                        target_dtype = (
                            param.dtype if value.is_floating_point() else value.dtype
                        )
                        state[key] = value.to(device=param.device, dtype=target_dtype)
                    elif isinstance(value, dict):
                        # Handle nested dictionaries (e.g., for step tracking in some optimizers)
                        for k, v in value.items():
                            if torch.is_tensor(v):
                                target_dtype = (
                                    param.dtype if v.is_floating_point() else v.dtype
                                )
                                value[k] = v.to(device=param.device, dtype=target_dtype)

    def get_state_dict(self) -> Dict[str, Any]:
        state_dict = {
            "policy_model": self._policy_model.state_dict(),
            "value_model": self._value_model.state_dict(),
            "value_head": self._value_head.state_dict(),
            "optimizer": self.optimizer.state_dict()
        }
        return state_dict

    def get_state_dict_lora(self) -> Dict[str, Any]:
        state_dict = {
            "policy_model": get_peft_model_state_dict(self._policy_model),
            "value_model": get_peft_model_state_dict(self._value_model),
            "value_head": self._value_head.state_dict(),
            "optimizer": self.optimizer.state_dict()
        }
        return state_dict

    def load_from_dict(self, state_dict: dict = None):
        if state_dict is not None:
            self._policy_model.load_state_dict(state_dict["policy_model"])
            self._value_model.load_state_dict(state_dict["value_model"])
            self._value_head.load_state_dict(state_dict["value_head"])
            self.optimizer.load_state_dict(state_dict["optimizer"])
            self._move_optimizer_state_to_param_device()

    def load_from_dict_lora(self, state_dict: dict = None):
        if state_dict is not None:
            set_peft_model_state_dict(self._policy_model, state_dict["policy_model"])
            set_peft_model_state_dict(self._value_model, state_dict["value_model"])
            set_peft_model_state_dict(self._ref_model, state_dict["policy_model"])
            self._value_head.load_state_dict(state_dict["value_head"])
            # Move models to device first BEFORE loading optimizer state
            if hasattr(self._policy_model, 'device'):
                self._policy_model.to(self._policy_model.device)
            if hasattr(self._value_model, 'device'):
                self._value_model.to(self._value_model.device)
            if hasattr(self._ref_model, 'device'):
                self._ref_model.to(self._ref_model.device)
            self._value_head.to(self._policy_model.device if hasattr(self._policy_model, 'device') else 'cuda')
            # Now load optimizer state and move to device
            self.optimizer.load_state_dict(state_dict["optimizer"])
            self._move_optimizer_state_to_param_device()
            

class MaskableActorCriticWarmStartMixin:
    def _move_optimizer_state_to_param_device(self):
        for group in self.optimizer.param_groups:
            for param in group.get("params", []):
                state = self.optimizer.state.get(param)
                if not state:
                    continue
                for key, value in state.items():
                    if torch.is_tensor(value):
                        target_dtype = (
                            param.dtype if value.is_floating_point() else value.dtype
                        )
                        state[key] = value.to(device=param.device, dtype=target_dtype)
                    elif isinstance(value, dict):
                        # Handle nested dictionaries (e.g., for step tracking in some optimizers)
                        for k, v in value.items():
                            if torch.is_tensor(v):
                                target_dtype = (
                                    param.dtype if v.is_floating_point() else v.dtype
                                )
                                value[k] = v.to(device=param.device, dtype=target_dtype)

    def get_state_dict(self) -> Dict[str, Any]:
        state_dict = {
            "policy_model": self._policy_model.state_dict(),
            "value_model": self._value_model.state_dict(),
            "value_head": self._value_head.state_dict(),
            "mask_model": self._mask_model.state_dict(),
            "optimizer": self.optimizer.state_dict()
        }
        return state_dict

    def load_from_dict(self, state_dict: dict = None):
        if state_dict is not None:
            self._policy_model.load_state_dict(state_dict["policy_model"])
            self._value_model.load_state_dict(state_dict["value_model"])
            self._value_head.load_state_dict(state_dict["value_head"])
            self.optimizer.load_state_dict(state_dict["optimizer"])
            self._move_optimizer_state_to_param_device()


################## Algorithm Warm Start Mixins#######################################
class OnPolicyWarmStartMixin:
    def get_state_dict(self) -> Dict[str, Any]:
        # just the kl controller state is sufficient for onpolicy algs
        state_dict = {
            "kl_controller_state": self._kl_controller.get_state_dict(),
        }
        return state_dict

    def get_state_dict_lora(self) -> Dict[str, Any]:
        # just the kl controller state is sufficient for onpolicy algs
        state_dict = {
            "kl_controller_state": self._kl_controller.get_state_dict(),
        }
        return state_dict

    def load_from_dict(self, state_dict: Dict[str, Any]) -> Dict[str, Any]:
        if state_dict is not None:
            self._kl_controller.load_from_state_dict(
                state_dict["kl_controller_state"])


class OffPolicyWarmStartMixin:
    def get_state_dict(self) -> Dict[str, Any]:
        # TBD: just buffer is sufficient? or is there something else?
        state_dict = {
            "replay_buffer": self.replay_buffer.get_state_dict(),
        }
        return state_dict

    def load_from_dict(self, state_dict: Dict[str, Any]) -> Dict[str, Any]:
        if state_dict is not None:
            self.replay_buffer.load_from_state_dict(
                state_dict["replay_buffer"])


################## Trainer Warm Start Mixins#######################################
class TrainerWarmStartMixin:
    def _get_recent_ckpt_path(self, tracker: Tracker):
        try:
            checkpoints = os.listdir(tracker.checkpoint_base_path)
        except:
            os.makedirs(tracker.checkpoint_base_path)
            checkpoints = os.listdir(tracker.checkpoint_base_path)

        if len(checkpoints) == 0:
            return None, None

        sorted_ckpts = sorted(checkpoints, reverse=True,
                              key=lambda ckpt: int(ckpt.split("_")[1]))
        recent_ckpt = sorted_ckpts[0]
        recent_ckpt_id = int(recent_ckpt.split("_")[1])

        recent_ckpt_path = os.path.join(
            tracker.checkpoint_base_path, f"checkpoint_{recent_ckpt_id}")
        return recent_ckpt_path, recent_ckpt_id

    def load_trainer_state(self, tracker: Tracker):
        recent_ckpt_path, _ = self._get_recent_ckpt_path(tracker)
        # recent_ckpt_path = '/mnt/workspace/user/gaojingsheng/LLM/retrieval/RL4LMs/rl4lm_exps/rl4lm_experiment_bing_env_v4/checkpoints/checkpoint_4'
        # recent_ckpt_path = '/mnt/workspace/user/gaojingsheng/LLM/retrieval/RL4LMs/rl4lm_exps/rl4lm_experiment_bing_env_v4/checkpoints/checkpoint_0'
        state_dict = None
        try:
            if recent_ckpt_path is not None:
                # state_dict = torch.load(
                #     recent_ckpt_path, map_location=torch.device("cuda"))
                state_dict = torch.load(
                    recent_ckpt_path,
                    map_location=torch.device("cpu"),
                    weights_only=False,
                )
                tracker.log_info("Model checkpoint found - Warm starting")
                self._policy_state_dict = state_dict["policy_state"]
                self._alg_state_dict = state_dict["alg_state"]
                self._trainer_state = state_dict["trainer_state"]
                print(f"Loaded the current trainer state from: {self._trainer_state}")
                tracker.log_info(
                    f"Loaded the current trainer state from: {self._trainer_state}")
            else:
                self._policy_state_dict = None
                self._alg_state_dict = None
                self._trainer_state = {
                    "current_iter": 0,
                }
        except Exception as e:
            tracker.log_info(f"Exception while doing warm start {e}")
            tracker.log_info(
                f"Checkpoint may be corrupted...skipping warm start")
            self._policy_state_dict = None
            self._alg_state_dict = None
            self._trainer_state = {
                "current_iter": 0,
            }

    def save_trainer_state(self, tracker: Tracker,
                           policy: LMActorCriticPolicy,
                           trainer_state: Dict[str, Any]):
        full_state = {
            "alg_state": self._alg.get_state_dict(),
            "policy_state": policy.get_state_dict(),
            "trainer_state": trainer_state
        }
        _, recent_ckpt_id = self._get_recent_ckpt_path(tracker)

        # hot fix - just to save only the last checkpoint (overwrite)
        new_ckpt_id = 0 if recent_ckpt_id is None else recent_ckpt_id + 1
        new_ckpt_path = os.path.join(
            tracker.checkpoint_base_path, f"checkpoint_{new_ckpt_id}")
        torch.save(full_state, new_ckpt_path, pickle_protocol=4)

    def save_trainer_state_lora(self, tracker: Tracker,
                           policy: LMActorCriticPolicy,
                           trainer_state: Dict[str, Any]):

        full_state = {
            "alg_state": self._alg.get_state_dict_lora(), # {'kl_controller_state': {'target_kl': 0.2, 'current_kl_coeff': 0.0009039207954255647}}
            "policy_state": policy.get_state_dict_lora(),
            "trainer_state": trainer_state # {'current_iter': num}
        }
        _, recent_ckpt_id = self._get_recent_ckpt_path(tracker)

        # hot fix - just to save only the last checkpoint (overwrite)
        new_ckpt_id = 0 if recent_ckpt_id is None else recent_ckpt_id + 1
        new_ckpt_path = os.path.join(
            tracker.checkpoint_base_path, f"checkpoint_{new_ckpt_id}")

        torch.save(full_state, new_ckpt_path, pickle_protocol=4)
