"""Make a Stage 2 (moving base) warm-start checkpoint from a Stage 1 round-5 checkpoint.

Stage 2 adds 3 actions (the base twist) and, in the observations, the 3 last base actions
(inside the last-action block) and the base velocity (3, after the reference velocity):

  actor  Stage 1 (102): command 18 | hand pose 18 | joint pos 18 | joint vel 18 |
                        last action 18 | ref vel 12
  actor  Stage 2 (108): same, but last action 21 (18 + 3 base) | ref vel 12 | base vel 3
  critic: the same, followed by the 18 torque fractions in both.

New input columns get zero weights and new output rows (base twist) get zero weights and bias,
so the network starts out computing exactly the Stage 1 policy with the base standing still.
The new outputs' action noise starts at NEW_STD so the base gets explored. The observation
normalizer of the new inputs starts at mean 0 and variance BASE_ACTION_VAR / BASE_VEL_VAR (the
expected spread of actions ~N(0, 0.5^2) and of base speeds up to the 0.6 m/s / 1 rad/s limits),
with the source's sample count, as in scripts/warm_start.py. Adam moments are padded with zeros;
the iteration counter is reset.

usage: mjlab/.venv/bin/python scripts/warm_start_mobile.py <stage1 model.pt> <out model_0.pt>
"""

import sys
from pathlib import Path

import torch

NEW_STD = 0.5
BASE_ACTION_VAR = (0.25, 0.25, 0.25)
BASE_VEL_VAR = (0.09, 0.09, 0.25)
# Where to insert, in source column indices: 3 base actions before column 90 (after the 18
# joint actions), 3 base velocities before column 102 (after the reference velocity).
INSERTS = ((90, 3, BASE_ACTION_VAR), (102, 3, BASE_VEL_VAR))


def insert_cols(t: torch.Tensor, fill: list) -> torch.Tensor:
  """fill: [(source index, values (..., n))]; inserted from the last to the first."""
  for at, v in sorted(fill, key=lambda x: -x[0]):
    t = torch.cat([t[..., :at], v.to(t.dtype), t[..., at:]], dim=-1)
  return t


def main():
  src, dst = sys.argv[1], Path(sys.argv[2])
  ck = torch.load(src, map_location="cpu", weights_only=False)
  first_layer_shapes = set()
  for key in ("actor_state_dict", "critic_state_dict"):
    sd = ck[key]
    w = sd["mlp.0.weight"]
    first_layer_shapes.add(tuple(w.shape))
    sd["mlp.0.weight"] = insert_cols(w, [(at, torch.zeros(w.shape[0], n)) for at, n, _ in INSERTS])
    for name, val in (("_mean", lambda var: torch.zeros(1, len(var))),
                      ("_var", lambda var: torch.tensor([var])),
                      ("_std", lambda var: torch.tensor([var]).sqrt())):
      k = f"obs_normalizer.{name}"
      sd[k] = insert_cols(sd[k], [(at, val(var)) for at, _, var in INSERTS])
  a = ck["actor_state_dict"]
  out_w_shape = tuple(a["mlp.6.weight"].shape)
  a["mlp.6.weight"] = torch.cat([a["mlp.6.weight"], torch.zeros(3, out_w_shape[1])])
  a["mlp.6.bias"] = torch.cat([a["mlp.6.bias"], torch.zeros(3)])
  a["distribution.std_param"] = torch.cat([a["distribution.std_param"], torch.full((3,), NEW_STD)])

  padded = 0
  for state in ck["optimizer_state_dict"]["state"].values():
    for name in ("exp_avg", "exp_avg_sq"):
      t = state.get(name)
      if t is None:
        continue
      if tuple(t.shape) in first_layer_shapes:
        state[name] = insert_cols(t, [(at, torch.zeros(t.shape[0], n)) for at, n, _ in INSERTS])
      elif tuple(t.shape) == out_w_shape:
        state[name] = torch.cat([t, torch.zeros(3, t.shape[1])])
      elif tuple(t.shape) == (out_w_shape[0],):
        state[name] = torch.cat([t, torch.zeros(3)])
      else:
        continue
      padded += 1
  # actor + critic first layers (2), actor output weight (1), output bias and std (2); x2 moments
  assert padded == 10, f"expected to pad 10 optimizer moments, padded {padded}"
  ck["iter"] = 0
  ck["infos"] = {"env_state": {"common_step_counter": 0}, "warm_start_from": src}
  dst.parent.mkdir(parents=True, exist_ok=True)
  torch.save(ck, dst)
  print(f"wrote {dst}: actor input {tuple(a['mlp.0.weight'].shape)}, "
        f"critic input {tuple(ck['critic_state_dict']['mlp.0.weight'].shape)}, "
        f"actions {tuple(a['mlp.6.weight'].shape)}")


if __name__ == "__main__":
  main()
