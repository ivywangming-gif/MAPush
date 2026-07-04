import os
import random
from pathlib import Path
from copy import deepcopy

import isaacgym
import numpy as np
import torch
from isaacgym import gymtorch
from isaacgym.torch_utils import get_euler_xyz
from openrl.configs.config import create_config_parser

from openrl_ws.utils import parse_arguments, make_env
from mqe.envs.utils import custom_cfg


def build_args():
    parser = create_config_parser()
    custom_parameters = [
        {"name": "--task", "type": str, "default": "go1push_mid", "help": "task name"},
        {"name": "--exp_name", "type": str, "default": "longbox_cem_teacher_v0", "help": "experiment name"},
        {"name": "--algo", "type": str, "default": "ppo", "help": "algo name"},
        {"name": "--checkpoint", "type": str, "default": "/None", "help": "unused here"},
        {"name": "--headless", "action": "store_true", "default": True, "help": "headless"},
        {"name": "--rl_device", "type": str, "default": "cuda:0", "help": "rl device"},
        {"name": "--num_envs", "type": int, "default": 64, "help": "must equal CEM population"},

        {"name": "--cem_population", "type": int, "default": 64, "help": "CEM population"},
        {"name": "--cem_elite", "type": int, "default": 8, "help": "CEM elite count"},
        {"name": "--cem_iters", "type": int, "default": 3, "help": "CEM iterations"},
        {"name": "--cem_horizon", "type": int, "default": 5, "help": "macro-action horizon"},
        {"name": "--repeat", "type": int, "default": 3, "help": "repeat each macro action"},
        {"name": "--episodes", "type": int, "default": 8, "help": "episodes to collect"},
        {"name": "--steps_per_episode", "type": int, "default": 5, "help": "teacher decisions per episode"},
        {"name": "--dataset", "type": str, "default": "./datasets/longbox_cem_teacher_v0_small.pt", "help": "save path"},
        {"name": "--min_std", "type": float, "default": 0.12, "help": "minimum CEM std"},
        {"name": "--init_std", "type": float, "default": 0.85, "help": "initial CEM std"},
    ]
    args = parse_arguments(parser, custom_parameters=custom_parameters)
    if not hasattr(args, "record_video"):
        args.record_video = False
    if not hasattr(args, "exp_name"):
        args.exp_name = "longbox_cem_teacher_v0"
    if args.num_envs != args.cem_population:
        raise ValueError(f"--num_envs must equal --cem_population. Got {args.num_envs} vs {args.cem_population}")
    return args


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def wrap_to_pi(x):
    return (x + torch.pi) % (2 * torch.pi) - torch.pi


def get_mid_raw(vec_env):
    mid = vec_env.env
    raw = mid.env
    return mid, raw


def snapshot_env0(mid, raw):
    n = raw.num_envs
    root_view = raw.all_root_states.view(n, -1, 13)
    dof_view = raw.all_dof_states.view(n, -1, 2)

    snap = {
        "root0": root_view[0].detach().clone(),
        "dof0": dof_view[0].detach().clone(),
        "origin0": raw.env_origins[0].detach().clone(),
        "raw_attrs": {},
        "mid_last_box_state": None,
    }

    raw_names = [
        "episode_length_buf",
        "reset_buf",
        "time_out_buf",
        "finished_buf",
        "exception_buf",
        "value_exception_buf",
        "init_reset_buf",
        "init_finished_buf",
        "init_episode_length_buf",
        "last_init_finished_buf",
        "collision_degree_buf",
        "collaboration_degree_buf",
        "actions",
        "last_actions",
        "commands",
    ]
    for name in raw_names:
        if hasattr(raw, name):
            val = getattr(raw, name)
            if torch.is_tensor(val) and val.shape[0] == n:
                snap["raw_attrs"][name] = val[0].detach().clone()

    if getattr(mid, "last_box_state", None) is not None:
        if torch.is_tensor(mid.last_box_state) and mid.last_box_state.shape[0] == n:
            snap["mid_last_box_state"] = mid.last_box_state[0].detach().clone()

    return snap


def restore_broadcast(snap, mid, raw):
    n = raw.num_envs
    device = raw.device
    root_view = raw.all_root_states.view(n, -1, 13)
    dof_view = raw.all_dof_states.view(n, -1, 2)

    root = snap["root0"].to(device).unsqueeze(0).repeat(n, 1, 1)
    delta_origin = raw.env_origins - snap["origin0"].to(device).unsqueeze(0)
    root[:, :, :3] += delta_origin.unsqueeze(1)
    root_view[:] = root

    dof = snap["dof0"].to(device).unsqueeze(0).repeat(n, 1, 1)
    dof_view[:] = dof

    for name, val0 in snap["raw_attrs"].items():
        if hasattr(raw, name):
            target = getattr(raw, name)
            val0 = val0.to(device)
            reps = [n] + [1] * val0.dim()
            target[:] = val0.unsqueeze(0).repeat(*reps)

    if snap["mid_last_box_state"] is None:
        mid.last_box_state = None
    else:
        mid.last_box_state = snap["mid_last_box_state"].to(device).unsqueeze(0).repeat(n, 1)

    env_ids = torch.arange(n, device=device)

    actor_ids = raw.actor_indices[env_ids].view(-1).to(device=device, dtype=torch.int32)
    raw.gym.set_actor_root_state_tensor_indexed(
        raw.sim,
        gymtorch.unwrap_tensor(raw.all_root_states),
        gymtorch.unwrap_tensor(actor_ids),
        len(actor_ids),
    )

    if getattr(raw, "num_actions_npc", 0) > 0:
        dof_actor_ids = raw.actor_indices[env_ids].view(-1).to(device=device, dtype=torch.int32)
    else:
        dof_actor_ids = raw.agent_indices[env_ids].view(-1).to(device=device, dtype=torch.int32)

    raw.gym.set_dof_state_tensor_indexed(
        raw.sim,
        gymtorch.unwrap_tensor(raw.all_dof_states),
        gymtorch.unwrap_tensor(dof_actor_ids),
        len(dof_actor_ids),
    )

    raw.gym.refresh_actor_root_state_tensor(raw.sim)
    raw.gym.refresh_dof_state_tensor(raw.sim)
    raw.gym.refresh_net_contact_force_tensor(raw.sim)


def rot2d(theta):
    c = torch.cos(theta)
    s = torch.sin(theta)
    return torch.stack(
        [
            torch.stack([c, -s], dim=-1),
            torch.stack([s, c], dim=-1),
        ],
        dim=-2,
    )


def box_target_states(mid, raw):
    n = raw.num_envs
    npc = mid.root_states_npc.reshape(n, mid.num_npcs, -1)
    box = npc[:, 0, :]
    target = npc[:, 1, :]
    return box, target


def vertex_distance(mid, box, target):
    vertices = torch.tensor(mid.cfg.asset.vertex_list, device=box.device).float()
    box_yaw = torch.stack(get_euler_xyz(box[:, 3:7]), dim=1)[:, 2]
    target_yaw = torch.stack(get_euler_xyz(target[:, 3:7]), dim=1)[:, 2]

    rb = rot2d(box_yaw)
    rt = rot2d(target_yaw)

    vb = torch.einsum("nij,vj->nvi", rb, vertices) + box[:, None, :2]
    vt = torch.einsum("nij,vj->nvi", rt, vertices) + target[:, None, :2]

    return torch.mean(torch.norm(vb - vt, dim=-1), dim=1)


def pose_metrics(mid, raw):
    raw.gym.refresh_actor_root_state_tensor(raw.sim)
    box, target = box_target_states(mid, raw)

    box_yaw = torch.stack(get_euler_xyz(box[:, 3:7]), dim=1)[:, 2]
    target_yaw = torch.stack(get_euler_xyz(target[:, 3:7]), dim=1)[:, 2]

    pos_err = torch.norm(box[:, :2] - target[:, :2], dim=1)
    yaw_err = torch.abs(wrap_to_pi(box_yaw - target_yaw))
    vdist = vertex_distance(mid, box, target)

    return {
        "pos": pos_err,
        "yaw": yaw_err,
        "vertex": vdist,
    }



def heuristic_action_from_obs(obs0, mid):
    """
    Build an action mean from current local mid-level obs.
    obs format for general_dist=True:
      [target_xy(2), target_yaw(1), box_xy(2), box_yaw(1), other_agent(3), optional pose_twist(6), optional mode(3)]
    action is local velocity command for each robot: [vx, vy, wz].
    """
    device = obs0.device
    num_agents = obs0.shape[0]
    act_dim = mid.action_space.shape[0]

    act = torch.zeros(num_agents, act_dim, device=device)

    if obs0.shape[-1] < 6:
        return act

    target_xy = obs0[:, 0:2]
    target_yaw = obs0[:, 2]
    box_xy = obs0[:, 3:5]
    box_yaw = obs0[:, 5]

    yaw_err = (target_yaw - box_yaw + torch.pi) % (2 * torch.pi) - torch.pi
    rot_mode = torch.abs(yaw_err) > 0.22

    half_x = 0.80
    half_y = 0.40

    for i in range(num_agents):
        b = box_xy[i]
        byaw = box_yaw[i]
        cy = torch.cos(byaw)
        sy = torch.sin(byaw)
        R = torch.stack([
            torch.stack([cy, -sy]),
            torch.stack([sy,  cy]),
        ], dim=0)

        if rot_mode[i]:
            s = torch.where(yaw_err[i] >= 0, torch.tensor(1.0, device=device), torch.tensor(-1.0, device=device))
            if i == 0:
                role_obj = torch.tensor([0.95 * half_x, -1.25 * half_y], device=device) * torch.stack([torch.tensor(1.0, device=device), s])
            else:
                role_obj = torch.tensor([-0.95 * half_x, 1.25 * half_y], device=device) * torch.stack([torch.tensor(1.0, device=device), s])
            contact = b + R @ role_obj
        else:
            d = target_xy[i] - b
            d = d / (torch.norm(d) + 1e-6)
            perp = torch.stack([-d[1], d[0]])
            side = -0.45 if i == 0 else 0.45
            contact = b - 0.95 * d + side * perp

        dist = torch.norm(contact)
        direction = contact / (dist + 1e-6)

        # approach contact aggressively; wrapper will scale action by 0.5 before mid wrapper.
        lin = torch.clamp(2.2 * direction, -2.0, 2.0)

        # yaw command turns robot toward contact point.
        heading = torch.atan2(contact[1], contact[0])
        wz = torch.clamp(1.5 * heading, -2.0, 2.0)

        # If already close to contact, push toward box center / rotational contact.
        if dist < 0.55:
            push_dir = b - contact
            push_dir = push_dir / (torch.norm(push_dir) + 1e-6)
            lin = torch.clamp(2.0 * push_dir, -2.0, 2.0)
            if rot_mode[i]:
                wz = torch.clamp(2.0 * torch.sign(yaw_err[i]), -2.0, 2.0)

        act[i, 0:2] = lin
        act[i, 2] = wz

    return act


@torch.no_grad()
def cem_search(vec_env, obs_np, snap, args):
    mid, raw = get_mid_raw(vec_env)
    device = raw.device
    pop = args.cem_population
    elite = args.cem_elite
    horizon = args.cem_horizon
    repeat = args.repeat
    num_agents = mid.num_agents
    act_dim = mid.action_space.shape[0]

    restore_broadcast(snap, mid, raw)
    m0 = pose_metrics(mid, raw)
    v0 = m0["vertex"][0].detach()
    p0 = m0["pos"][0].detach()
    y0 = m0["yaw"][0].detach()

    obs0 = torch.as_tensor(obs_np[0], dtype=torch.float32, device=device)
    heuristic = heuristic_action_from_obs(obs0, mid)
    mean = heuristic.unsqueeze(0).repeat(horizon, 1, 1)
    std = torch.ones_like(mean) * args.init_std

    best_score = None
    best_seq = None
    best_info = None

    for cem_it in range(args.cem_iters):
        seq = mean.unsqueeze(0) + std.unsqueeze(0) * torch.randn(pop, horizon, num_agents, act_dim, device=device)
        seq = torch.clamp(seq, -2.0, 2.0)

        restore_broadcast(snap, mid, raw)

        done_any = torch.zeros(pop, dtype=torch.bool, device=device)
        success_any = torch.zeros(pop, dtype=torch.bool, device=device)
        action_energy = torch.zeros(pop, device=device)

        for h in range(horizon):
            action_h = seq[:, h]
            action_energy += torch.mean(action_h ** 2, dim=(1, 2))
            action_np = action_h.detach().cpu().numpy().astype(np.float32)

            for _ in range(repeat):
                obs_np, reward_np, done_np, info = vec_env.step(action_np)
                done_t = torch.as_tensor(done_np[:, 0], device=device, dtype=torch.bool)
                done_any |= done_t

                if hasattr(raw, "finished_buf"):
                    success_any |= raw.finished_buf.detach().clone().to(torch.bool)

        m1 = pose_metrics(mid, raw)
        v1 = m1["vertex"]
        p1 = m1["pos"]
        y1 = m1["yaw"]

        score = (
            7.0 * (v0 - v1)
            + 2.5 * (y0 - y1)
            + 1.5 * (p0 - p1)
            - 0.04 * action_energy
        )

        score = torch.where(success_any, score + 25.0, score)
        score = torch.where(done_any & (~success_any), score - 25.0, score)

        top_val, top_idx = torch.topk(score, k=elite, largest=True)
        elite_seq = seq[top_idx]

        new_mean = elite_seq.mean(dim=0)
        new_std = elite_seq.std(dim=0).clamp(args.min_std, 1.25)

        mean = 0.35 * mean + 0.65 * new_mean
        std = 0.35 * std + 0.65 * new_std

        if best_score is None or top_val[0].item() > best_score:
            best_score = top_val[0].item()
            best_seq = seq[top_idx[0]].detach().clone()
            best_info = {
                "cem_iter": cem_it,
                "score": best_score,
                "v0": v0.item(),
                "v1": v1[top_idx[0]].item(),
                "p0": p0.item(),
                "p1": p1[top_idx[0]].item(),
                "y0": y0.item(),
                "y1": y1[top_idx[0]].item(),
                "done": bool(done_any[top_idx[0]].item()),
                "success": bool(success_any[top_idx[0]].item()),
            }

    return best_seq, best_info


def safe_meta(args):
    out = {}
    for k, v in vars(args).items():
        if isinstance(v, (str, int, float, bool, type(None))):
            out[k] = v
        elif isinstance(v, (list, tuple)):
            if all(isinstance(x, (str, int, float, bool, type(None))) for x in v):
                out[k] = list(v)
        elif isinstance(v, dict):
            safe_dict = {}
            ok = True
            for kk, vv in v.items():
                if isinstance(vv, (str, int, float, bool, type(None))):
                    safe_dict[str(kk)] = vv
                else:
                    ok = False
                    break
            if ok:
                out[k] = safe_dict
    return out


def main():
    args = build_args()
    set_seed(getattr(args, "seed", 21))

    Path(args.dataset).parent.mkdir(parents=True, exist_ok=True)

    print("======================================================")
    print("CEM teacher collection")
    print("dataset:", args.dataset)
    print("num_envs/pop:", args.num_envs)
    print("episodes:", args.episodes)
    print("steps_per_episode:", args.steps_per_episode)
    print("cem_iters:", args.cem_iters)
    print("horizon:", args.cem_horizon)
    print("repeat:", args.repeat)
    print("======================================================")

    vec_env, _ = make_env(args, custom_cfg(args))
    mid, raw = get_mid_raw(vec_env)

    obs_list = []
    act_list = []
    info_list = []

    obs_np = vec_env.reset()

    total = 0
    for ep in range(args.episodes):
        obs_np = vec_env.reset()

        for step_id in range(args.steps_per_episode):
            snap = snapshot_env0(mid, raw)
            obs0 = torch.as_tensor(obs_np[0], dtype=torch.float32)

            best_seq, info = cem_search(vec_env, obs_np, snap, args)

            restore_broadcast(snap, mid, raw)

            # Execute the whole best sequence on env0.
            # Save obs/action pairs along the executed sequence.
            seq_improve = (info["v0"] - info["v1"]) + 0.5 * (info["y0"] - info["y1"])
            if seq_improve <= 0.01:
                print(
                    f"[reject] ep={ep:03d} step={step_id:03d} "
                    f"score={info['score']:.4f} "
                    f"v {info['v0']:.3f}->{info['v1']:.3f} "
                    f"yaw {info['y0']:.3f}->{info['y1']:.3f} "
                    f"pos {info['p0']:.3f}->{info['p1']:.3f} "
                    f"done={info['done']} success={info['success']}"
                )
                obs_np = vec_env.reset()
                break

            done_env0 = False
            for h in range(best_seq.shape[0]):
                obs_list.append(torch.as_tensor(obs_np[0], dtype=torch.float32).cpu())
                act_list.append(best_seq[h].cpu())
                info_h = dict(info)
                info_h["macro_h"] = h
                info_list.append(info_h)
                total += 1

                action_all = np.zeros((args.num_envs, mid.num_agents, mid.action_space.shape[0]), dtype=np.float32)
                action_all[0] = best_seq[h].detach().cpu().numpy().astype(np.float32)

                for _rep in range(args.repeat):
                    obs_np, reward_np, done_np, _ = vec_env.step(action_all)
                    if bool(done_np[0, 0]):
                        done_env0 = True
                        break

                if done_env0:
                    break

            print(
                f"[sample {total:05d}] ep={ep:03d} step={step_id:03d} "
                f"score={info['score']:.4f} "
                f"v {info['v0']:.3f}->{info['v1']:.3f} "
                f"yaw {info['y0']:.3f}->{info['y1']:.3f} "
                f"pos {info['p0']:.3f}->{info['p1']:.3f} "
                f"saved_seq={best_seq.shape[0]} done={info['done']} success={info['success']}"
            )

            if done_env0:
                break

        if (ep + 1) % 2 == 0:
            tmp = {
                "obs": torch.stack(obs_list, dim=0),
                "actions": torch.stack(act_list, dim=0),
                "info": info_list,
                "meta": safe_meta(args),
            }
            torch.save(tmp, args.dataset)
            print(f"[saved partial] {args.dataset}, samples={len(obs_list)}")

    if len(obs_list) == 0:
        print("======================================================")
        print("NO ACCEPTED SAMPLES. Nothing saved.")
        print("Try larger horizon/repeat/population or inspect heuristic.")
        print("======================================================")
        return

    data = {
        "obs": torch.stack(obs_list, dim=0),
        "actions": torch.stack(act_list, dim=0),
        "info": info_list,
        "meta": safe_meta(args),
    }
    torch.save(data, args.dataset)
    print("======================================================")
    print("saved:", args.dataset)
    print("samples:", len(obs_list))
    print("obs shape:", tuple(data["obs"].shape))
    print("action shape:", tuple(data["actions"].shape))
    print("======================================================")


if __name__ == "__main__":
    main()
