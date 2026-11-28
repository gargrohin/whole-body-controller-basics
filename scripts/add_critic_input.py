"""Append critic-only observation inputs to a checkpoint (Stage 2 round 2, run Q).

The new inputs go at the end of the critic's observation vector, with zero weights in the
critic's first layer (the value function starts out unchanged), a normalizer mean and variance
given on the command line, and zero Adam moments. The actor, the iteration counter and the
rest of the optimizer state are kept, so training resumes where the source stopped.

usage: mjlab/.venv/bin/python scripts/add_critic_input.py <src.pt> <dst.pt> <mean> <var> [...]
  (one mean/var pair per new input)
"""

import sys
from pathlib import Path

import torch


def main():
  src, dst = sys.argv[1], Path(sys.argv[2])
  pairs = [float(x) for x in sys.argv[3:]]
  mean, var = torch.tensor(pairs[0::2]), torch.tensor(pairs[1::2])
  n = len(mean)
  ck = torch.load(src, map_location="cpu", weights_only=False)
  sd = ck["critic_state_dict"]
  w = sd["mlp.0.weight"]
  old = tuple(w.shape)
  sd["mlp.0.weight"] = torch.cat([w, torch.zeros(w.shape[0], n)], dim=-1)
  sd["obs_normalizer._mean"] = torch.cat([sd["obs_normalizer._mean"], mean[None]], dim=-1)
  sd["obs_normalizer._var"] = torch.cat([sd["obs_normalizer._var"], var[None]], dim=-1)
  sd["obs_normalizer._std"] = torch.cat([sd["obs_normalizer._std"], var.sqrt()[None]], dim=-1)
  padded = 0
  for state in ck["optimizer_state_dict"]["state"].values():
    for name in ("exp_avg", "exp_avg_sq"):
      t = state.get(name)
      if t is not None and tuple(t.shape) == old:
        state[name] = torch.cat([t, torch.zeros(t.shape[0], n)], dim=-1)
        padded += 1
  assert padded == 2, f"expected 2 moments of shape {old}, padded {padded}"
  dst.parent.mkdir(parents=True, exist_ok=True)
  torch.save(ck, dst)
  print(f"wrote {dst}: critic input {old[1]} -> {old[1] + n}")


if __name__ == "__main__":
  main()
