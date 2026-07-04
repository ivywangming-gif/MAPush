import argparse
from pathlib import Path

import torch
import torch.nn as nn
from torch.utils.data import TensorDataset, DataLoader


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


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", type=str, default="./datasets/longbox_cem_teacher_v0_small.pt")
    parser.add_argument("--save", type=str, default="./datasets/longbox_bc_policy_v0.pt")
    parser.add_argument("--epochs", type=int, default=120)
    parser.add_argument("--batch_size", type=int, default=1024)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--hidden", type=int, default=256)
    parser.add_argument("--device", type=str, default="cuda:0")
    args = parser.parse_args()

    data = torch.load(args.dataset, map_location="cpu")
    obs = data["obs"].float()
    actions = data["actions"].float()

    # [N, A, D] -> [N*A, D]
    obs = obs.reshape(-1, obs.shape[-1])
    actions = actions.reshape(-1, actions.shape[-1])

    obs_mean = obs.mean(dim=0)
    obs_std = obs.std(dim=0).clamp(min=1e-4)

    ds = TensorDataset(obs, actions)
    loader = DataLoader(ds, batch_size=args.batch_size, shuffle=True, drop_last=False)

    device = torch.device(args.device)
    model = BCPolicy(
        obs_dim=obs.shape[-1],
        act_dim=actions.shape[-1],
        obs_mean=obs_mean.to(device),
        obs_std=obs_std.to(device),
        hidden=args.hidden,
    ).to(device)

    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    loss_fn = nn.MSELoss()

    print("======================================================")
    print("BC training")
    print("dataset:", args.dataset)
    print("samples:", obs.shape[0])
    print("obs_dim:", obs.shape[-1], "act_dim:", actions.shape[-1])
    print("save:", args.save)
    print("======================================================")

    for epoch in range(args.epochs):
        total_loss = 0.0
        total_n = 0

        for b_obs, b_act in loader:
            b_obs = b_obs.to(device)
            b_act = b_act.to(device)

            pred = model(b_obs)
            loss = loss_fn(pred, b_act)

            opt.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()

            total_loss += loss.item() * b_obs.shape[0]
            total_n += b_obs.shape[0]

        if epoch % 10 == 0 or epoch == args.epochs - 1:
            print(f"epoch {epoch:04d} mse={total_loss / max(total_n, 1):.8f}")

    Path(args.save).parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "model_state_dict": model.state_dict(),
            "obs_dim": obs.shape[-1],
            "act_dim": actions.shape[-1],
            "hidden": args.hidden,
            "dataset": args.dataset,
        },
        args.save,
    )
    print("saved:", args.save)


if __name__ == "__main__":
    main()
