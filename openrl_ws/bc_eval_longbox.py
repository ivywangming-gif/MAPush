import random

import isaacgym
import numpy as np
import torch
import torch.nn as nn
from openrl.configs.config import create_config_parser

from openrl_ws.utils import parse_arguments, make_env
from mqe.envs.utils import custom_cfg


class BCPolicy(nn.Module):
    def __init__(self, obs_dim, act_dim, obs_mean, obs_std, hidden=256):
        super().__init__()
        self.register_buffer("obs_mean", obs_mean)
        self.register_buffer("obs_std", obs_std)
        self.net = nn.Sequential(
            nn.Linear(obs_dim, hidden),
            nn.ELU(),
            nn.Linear(hidden, hidden),
            nn.ELU(),
            nn.Linear(hidden, hidden),
            nn.ELU(),
            nn.Linear(hidden, act_dim),
        )

    def forward(self, obs):
        obs = (obs - self.obs_mean) / self.obs_std
        return torch.tanh(self.net(obs))


def build_args():
    parser = create_config_parser()
    custom_parameters = [
        {"name": "--task", "type": str, "default": "go1push_mid", "help": "task name"},
        {"name": "--algo", "type": str, "default": "ppo", "help": "algo name"},
        {"name": "--checkpoint", "type": str, "default": "/None", "help": "BC checkpoint"},
        {"name": "--headless", "action": "store_true", "default": True, "help": "headless"},
        {"name": "--rl_device", "type": str, "default": "cuda:0", "help": "device"},
        {"name": "--num_envs", "type": int, "default": 100, "help": "num envs"},
        {"name": "--seed", "type": int, "default": 21, "help": "seed"},
        {"name": "--max_steps", "type": int, "default": 220, "help": "safety max steps"},
    ]
    return parse_arguments(parser, custom_parameters=custom_parameters)


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def main():
    args = build_args()
    set_seed(args.seed)

    if args.checkpoint is None or args.checkpoint == "/None":
        raise ValueError("--checkpoint must point to BC policy .pt")

    device = torch.device(args.rl_device)
    ckpt = torch.load(args.checkpoint, map_location=device)

    dummy_mean = torch.zeros(ckpt["obs_dim"], device=device)
    dummy_std = torch.ones(ckpt["obs_dim"], device=device)
    policy = BCPolicy(
        obs_dim=ckpt["obs_dim"],
        act_dim=ckpt["act_dim"],
        obs_mean=dummy_mean,
        obs_std=dummy_std,
        hidden=ckpt.get("hidden", 256),
    ).to(device)
    policy.load_state_dict(ckpt["model_state_dict"])
    policy.eval()

    env, _ = make_env(args, custom_cfg(args))
    obs = env.reset()

    print("======================================================")
    print("BC eval")
    print("checkpoint:", args.checkpoint)
    print("num_envs:", args.num_envs)
    print("======================================================")

    steps = 0
    with torch.no_grad():
        while not torch.all(env.init_reset_buf):
            obs_t = torch.as_tensor(obs, dtype=torch.float32, device=device)
            n, a, d = obs_t.shape
            act = policy(obs_t.reshape(n * a, d)).reshape(n, a, -1)
            obs, reward, done, info = env.step(act.detach().cpu().numpy().astype(np.float32))

            steps += 1
            if steps >= args.max_steps:
                print("hit max_steps:", args.max_steps)
                break

    success_rate = torch.mean(env.init_finished_buf.to(torch.float))
    finished_time = torch.mean(env.init_episode_length_buf * env.dt)

    if torch.any(env.init_finished_buf):
        collision_degree = torch.mean(
            env.collision_degree_buf[env.init_finished_buf] /
            env.init_episode_length_buf[env.init_finished_buf]
        )
        collaboration_degree = torch.mean(
            env.collaboration_degree_buf[env.init_finished_buf] /
            env.init_episode_length_buf[env.init_finished_buf]
        )
    else:
        collision_degree = torch.tensor(float("nan"), device=env.device)
        collaboration_degree = torch.tensor(float("nan"), device=env.device)

    print("success rate:", success_rate.item())
    print("finished time:", finished_time.item())
    print("collision degree:", collision_degree.item())
    print("collaboration degree:", collaboration_degree.item())
    print("steps:", steps)


if __name__ == "__main__":
    main()
