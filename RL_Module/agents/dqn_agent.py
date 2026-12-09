"""ALG 2 - DQN with masked action selection at predict time."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple

import gymnasium as gym
import numpy as np
import torch
from stable_baselines3 import DQN
from stable_baselines3.common.callbacks import CheckpointCallback
from stable_baselines3.common.monitor import Monitor

from RL_Module import config
from RL_Module.agents.base_agent import BaseAgent
from RL_Module.environment.student_env import DQNSafeEnv, StudentEnv


def make_env(
    seed: int,
    use_emotion: bool = True,
    ablation_no_emotion: bool = False,
    obs_ablation: str = "full_emotion",
    emotion_dynamics: str = "full",
    include_persistent_obs: bool = False,
    obs_space_variant: Optional[str] = None,
    algo_tag: str = "dqn",
) -> gym.Env:
    env = StudentEnv(
        render_mode=config.RENDER_MODE,
        max_episode_steps=config.MAX_EPISODE_STEPS,
        population_seed=seed,
        use_emotion=use_emotion,
        ablation_no_emotion=ablation_no_emotion,
        obs_ablation=obs_ablation,
        emotion_dynamics=emotion_dynamics,
        include_persistent_obs=include_persistent_obs,
        obs_space_variant=obs_space_variant,
    )
    env = DQNSafeEnv(env, seed=seed)
    return Monitor(
        env,
        filename=str(config.LOGS_DIR / f"monitor_{algo_tag}_seed{seed}"),
    )


class MaskedDQN(DQN):
    """DQN whose behaviour policy only selects admissible actions.

    SB3's DQN has no action masking. Masking inside the environment (replacing
    an inadmissible action after it was chosen) makes the replay buffer store
    an action that was never executed. Here the mask is applied at selection
    time, in the warm-up, epsilon-random and greedy branches alike, so the
    stored action is always the executed one.

    The TD target ``max_a' Q(s', a')`` is not masked: the mask depends on the
    intervention-cooldown history, which is not part of the observation.
    """

    def _current_masks(self) -> np.ndarray:
        masks = self.env.env_method("get_action_mask")
        return np.stack([np.asarray(m, dtype=bool) for m in masks])

    def _sample_action(self, learning_starts, action_noise=None, n_envs=1):
        masks = self._current_masks()
        explore = self.num_timesteps < learning_starts
        actions = np.empty(n_envs, dtype=np.int64)
        q_values = None
        for i in range(n_envs):
            allowed = np.flatnonzero(masks[i])
            if len(allowed) == 0:
                allowed = np.arange(masks.shape[1])
            if explore or np.random.rand() < self.exploration_rate:
                actions[i] = int(np.random.choice(allowed))
            else:
                if q_values is None:
                    obs_t, _ = self.policy.obs_to_tensor(self._last_obs)
                    with torch.no_grad():
                        q_values = self.q_net(obs_t).cpu().numpy()
                q = q_values[i].copy()
                blocked = np.ones_like(q, dtype=bool)
                blocked[allowed] = False
                q[blocked] = -np.inf
                actions[i] = int(np.argmax(q))
        return actions, actions


class DQNAgent(BaseAgent):
    name = "DQN"

    def __init__(self):
        self.model: Optional[MaskedDQN] = None
        self._checkpoint_dir: Optional[Path] = None
        self._best_checkpoint: Optional[str] = None

    def train(
        self,
        env: gym.Env,
        total_timesteps: int,
        seed: int,
        hyperparams: Optional[Dict[str, Any]] = None,
    ) -> None:
        config.set_all_seeds(seed)
        hp = hyperparams or {}
        policy_kwargs = dict(net_arch=hp.get("net_arch", config.DQN_NET_ARCH))
        self.model = MaskedDQN(
            "MlpPolicy",
            env,
            learning_rate=hp.get("learning_rate", config.DQN_LEARNING_RATE),
            batch_size=hp.get("batch_size", config.DQN_BATCH_SIZE),
            buffer_size=hp.get("buffer_size", config.DQN_BUFFER_SIZE),
            gamma=hp.get("gamma", config.DQN_GAMMA),
            train_freq=hp.get("train_freq", config.DQN_TRAIN_FREQ),
            target_update_interval=hp.get(
                "target_update_interval", config.DQN_TARGET_UPDATE_INTERVAL
            ),
            exploration_fraction=hp.get(
                "exploration_fraction", config.DQN_EXPLORATION_FRACTION
            ),
            exploration_final_eps=hp.get(
                "exploration_final_eps", config.DQN_EXPLORATION_FINAL_EPS
            ),
            policy_kwargs=policy_kwargs,
            verbose=0,
            seed=seed,
        )
        self.model.learn(total_timesteps=total_timesteps)

    def train_with_checkpoints(
        self,
        env: gym.Env,
        total_timesteps: int,
        seed: int,
        hyperparams: Optional[Dict[str, Any]] = None,
        checkpoint_dir: Optional[str] = None,
        checkpoint_freq: int = 10_000,
    ) -> List[str]:
        """
        Train DQN saving checkpoints every checkpoint_freq steps.
        Returns list of saved checkpoint paths (sorted by step).
        """
        config.set_all_seeds(seed)
        hp = hyperparams or {}
        policy_kwargs = dict(net_arch=hp.get("net_arch", config.DQN_NET_ARCH))

        ckpt_path = Path(checkpoint_dir or config.MODELS_DIR / f"dqn_ckpts_seed{seed}")
        ckpt_path.mkdir(parents=True, exist_ok=True)
        self._checkpoint_dir = ckpt_path

        self.model = MaskedDQN(
            "MlpPolicy",
            env,
            learning_rate=hp.get("learning_rate", config.DQN_LEARNING_RATE),
            batch_size=hp.get("batch_size", config.DQN_BATCH_SIZE),
            buffer_size=hp.get("buffer_size", config.DQN_BUFFER_SIZE),
            gamma=hp.get("gamma", config.DQN_GAMMA),
            train_freq=hp.get("train_freq", config.DQN_TRAIN_FREQ),
            target_update_interval=hp.get(
                "target_update_interval", config.DQN_TARGET_UPDATE_INTERVAL
            ),
            exploration_fraction=hp.get(
                "exploration_fraction", config.DQN_EXPLORATION_FRACTION
            ),
            exploration_final_eps=hp.get(
                "exploration_final_eps", config.DQN_EXPLORATION_FINAL_EPS
            ),
            policy_kwargs=policy_kwargs,
            verbose=0,
            seed=seed,
        )
        callback = CheckpointCallback(
            save_freq=checkpoint_freq,
            save_path=str(ckpt_path),
            name_prefix="dqn",
            save_replay_buffer=False,
        )
        self.model.learn(total_timesteps=total_timesteps, callback=callback)

        paths = sorted(ckpt_path.glob("dqn_*_steps.zip"))
        return [str(p) for p in paths]

    def load_checkpoint(self, path: str) -> None:
        self.model = MaskedDQN.load(path)
        self._best_checkpoint = path

    def select_best_checkpoint(
        self,
        checkpoint_paths: List[str],
        eval_fn: Callable[["DQNAgent", int], float],
        seed: int,
    ) -> Tuple[str, float]:
        """Evaluate each checkpoint; load the one with highest eval_fn score."""
        best_path = checkpoint_paths[-1] if checkpoint_paths else ""
        best_score = -float("inf")
        for path in checkpoint_paths:
            self.load_checkpoint(path)
            score = eval_fn(self, seed)
            if score > best_score:
                best_score = score
                best_path = path
        if best_path:
            self.load_checkpoint(best_path)
            self._best_checkpoint = best_path
        return best_path, best_score

    def _masked_q_values(
        self, obs: np.ndarray, action_mask: Optional[np.ndarray] = None
    ) -> np.ndarray:
        with torch.no_grad():
            q_values = (
                self.model.q_net(torch.as_tensor(obs).float().unsqueeze(0))
                .detach()
                .cpu()
                .numpy()
                .flatten()
            )
        if action_mask is None:
            return q_values
        masked_q = q_values.copy()
        blocked = action_mask == 0 if action_mask.dtype != bool else ~action_mask
        masked_q[blocked] = -np.inf
        return masked_q

    def predict(
        self,
        obs: np.ndarray,
        action_mask: Optional[np.ndarray] = None,
        eval_mode: str = "greedy",
        epsilon: float = 0.05,
        temperature: float = 1.0,
    ) -> int:
        if self.model is None:
            raise RuntimeError("Model not trained.")
        if action_mask is None:
            action, _ = self.model.predict(obs, deterministic=(eval_mode == "greedy"))
            return int(action)

        masked_q = self._masked_q_values(obs, action_mask)
        valid = np.flatnonzero(np.isfinite(masked_q))
        if len(valid) == 0:
            return 0

        if eval_mode == "epsilon":
            if np.random.random() < epsilon:
                return int(np.random.choice(valid))
            return int(valid[np.argmax(masked_q[valid])])

        if eval_mode == "softmax":
            qv = masked_q[valid].astype(float)
            qv = qv - np.max(qv)
            temp = max(temperature, 1e-6)
            probs = np.exp(qv / temp)
            probs /= probs.sum()
            return int(np.random.choice(valid, p=probs))

        return int(valid[np.argmax(masked_q[valid])])

    def get_q_values(self, obs: np.ndarray) -> np.ndarray:
        with torch.no_grad():
            q = (
                self.model.q_net(torch.as_tensor(obs).float().unsqueeze(0))
                .detach()
                .cpu()
                .numpy()
                .flatten()
            )
        return q

    def save(self, path: str) -> None:
        if self.model:
            self.model.save(path)

    def load(self, path: str) -> None:
        self.model = MaskedDQN.load(path)

    def verify_obs_compat(self, env: gym.Env) -> None:
        """Raise ValueError if saved model input dim mismatches environment observation space."""
        if self.model is None:
            raise RuntimeError("Model not loaded.")
        expected = int(env.observation_space.shape[0])
        saved = int(self.model.observation_space.shape[0])
        if expected != saved:
            raise ValueError(
                f"Observation dimension mismatch: env expects {expected}, "
                f"model was trained with {saved}. "
                f"Set include_persistent_obs={'True' if saved == 7 else 'False'} "
                f"or retrain with the target observation space."
            )
