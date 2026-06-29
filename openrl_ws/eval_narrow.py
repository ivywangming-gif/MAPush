import isaacgym
import torch
import numpy as np

from isaacgym.torch_utils import get_euler_xyz
from openrl_ws.utils import make_env, get_args
from mqe.envs.utils import custom_cfg
from openrl.modules.common import PPONet
from openrl.runners.common import PPOAgent


# LongBox: 1.6m x 0.8m, door gap approximately 1.1m
L = 1.6
W = 0.8
DOOR_X = 5.0
DOOR_GAP = 1.1
MARGIN = 0.05
GOAL_XY = torch.tensor([8.8, 0.0], device="cuda")


def main():
    args = get_args()

    env, _ = make_env(args, custom_cfg(args))
    net = PPONet(env, cfg=args, device=args.rl_device)
    agent = PPOAgent(net)

    if args.checkpoint is None:
        raise RuntimeError("Please pass --checkpoint path/to/checkpoint.pt")

    agent.load(args.checkpoint)
    agent.set_env(env)

    obs = env.reset()

    # env is mqe_openrl_wrapper, env.env is Go1PushUpperWrapper
    wrapped = env.env
    num_envs = wrapped.num_envs
    device = wrapped.device

    strict_gate_pass = torch.zeros(num_envs, dtype=torch.bool, device=device)
    geometric_collision_risk = torch.zeros(num_envs, dtype=torch.bool, device=device)
    ever_near_gate = torch.zeros(num_envs, dtype=torch.bool, device=device)

    min_final_dist = torch.full((num_envs,), 1e9, device=device)
    min_projected_width_at_gate = torch.full((num_envs,), 1e9, device=device)

    max_steps = int(wrapped.cfg.env.episode_length_s / wrapped.dt) + 20

    for _ in range(max_steps):
        action, _ = agent.act(obs)
        obs, reward, done, info = env.step(action)

        wrapped = env.env
        root = wrapped.root_states_npc.reshape(wrapped.num_envs, wrapped.num_npcs, -1)

        # NPC index 0 is the physical pushed object
        origins = wrapped.env.env_origins
        box_pos = root[:, 0, :3] - origins
        box_quat = root[:, 0, 3:7]

        box_rpy = torch.stack(get_euler_xyz(box_quat), dim=1)
        theta = box_rpy[:, 2]
        theta = (theta + torch.pi) % (2 * torch.pi) - torch.pi

        projected_width = torch.abs(L * torch.sin(theta)) + torch.abs(W * torch.cos(theta))

        # Near the doorway line
        at_gate_x = torch.abs(box_pos[:, 0] - DOOR_X) < 0.65
        ever_near_gate |= at_gate_x

        # Whole projected width must fit through the gap
        fits_width = projected_width <= (DOOR_GAP - 2.0 * MARGIN)

        # Object center must also be centered enough in the gap
        centered_in_gap = torch.abs(box_pos[:, 1]) + projected_width / 2.0 <= (DOOR_GAP / 2.0 - MARGIN)

        strict_gate_pass |= at_gate_x & fits_width & centered_in_gap
        geometric_collision_risk |= at_gate_x & (~centered_in_gap)

        min_projected_width_at_gate = torch.where(
            at_gate_x,
            torch.minimum(min_projected_width_at_gate, projected_width),
            min_projected_width_at_gate,
        )

        final_dist = torch.norm(box_pos[:, :2] - GOAL_XY.unsqueeze(0), dim=1)
        min_final_dist = torch.minimum(min_final_dist, final_dist)

        if torch.all(torch.as_tensor(done, device=device)):
            break

    root = wrapped.root_states_npc.reshape(wrapped.num_envs, wrapped.num_npcs, -1)
    box_pos = root[:, 0, :3] - wrapped.env.env_origins
    box_quat = root[:, 0, 3:7]
    box_rpy = torch.stack(get_euler_xyz(box_quat), dim=1)
    theta = (box_rpy[:, 2] + torch.pi) % (2 * torch.pi) - torch.pi

    final_dist = torch.norm(box_pos[:, :2] - GOAL_XY.unsqueeze(0), dim=1)
    final_reached = final_dist < 1.0

    strict_success = strict_gate_pass & final_reached & (~geometric_collision_risk)

    print("final_reached:", final_reached.float().mean().item())
    print("ever_near_gate:", ever_near_gate.float().mean().item())
    print("strict_gate_pass:", strict_gate_pass.float().mean().item())
    print("geometric_collision_risk:", geometric_collision_risk.float().mean().item())
    print("strict_narrow_success:", strict_success.float().mean().item())

    print("\nPer-env debug:")
    for i in range(num_envs):
        min_width = min_projected_width_at_gate[i]
        if min_width > 1e8:
            min_width_value = None
        else:
            min_width_value = float(min_width)

        print(
            i,
            "final_dist=", float(final_dist[i]),
            "min_final_dist=", float(min_final_dist[i]),
            "final_yaw_rad=", float(theta[i]),
            "ever_near_gate=", bool(ever_near_gate[i]),
            "gate_pass=", bool(strict_gate_pass[i]),
            "collision_risk=", bool(geometric_collision_risk[i]),
            "min_projected_width_at_gate=", min_width_value,
            "strict_success=", bool(strict_success[i]),
        )


if __name__ == "__main__":
    main()
