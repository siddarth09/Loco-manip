"""Roll out a checkpoint on the current Boxcarry-G1-Teacher cfg (DR on), record box state when box_lost fires.

    python -m boxcarry.scripts.checks.rollout_box_lost <model.pt> <num_envs> <steps>
"""
import sys
from dataclasses import asdict
import numpy as np, torch
import boxcarry.tasks  # noqa
from boxcarry.tasks import mdp as M
from mjlab.tasks.registry import load_env_cfg, load_rl_cfg
from mjlab.envs import ManagerBasedRlEnv
from mjlab.rl import RslRlVecEnvWrapper, MjlabOnPolicyRunner

CK = sys.argv[1]; N = int(sys.argv[2]); STEPS = int(sys.argv[3])
cfg = load_env_cfg("Boxcarry-G1-Teacher"); cfg.scene.num_envs = N
rec = []
orig = M.box_lost
from mjlab.utils.lab_api.math import matrix_from_quat
def tilt(c, i):
    Rm = matrix_from_quat(c.box.data.root_link_quat_w[i]); return torch.acos(Rm[:, 2, 2].clamp(-1, 1))
def lowc(c, i):
    h = torch.tensor(c.cfg.box_half_extents, device=c.device)
    sg = torch.tensor([[x, y, z] for x in (-1, 1) for y in (-1, 1) for z in (-1, 1)], device=c.device, dtype=torch.float32)
    Rm = matrix_from_quat(c.box.data.root_link_quat_w[i])
    cz = torch.einsum('nj,kj->nk', Rm[:, 2, :], sg * h) + c.box.data.root_link_pos_w[i, 2:3]
    return cz.min(-1).values - c._env.scene.env_origins[i, 2]
def lost_rec(env, distance_m, command_name="motion"):
    out = orig(env, distance_m, command_name)
    c = M.cmd(env)
    rz = M.box_rest_z(env)
    if out.any():
        i = out.nonzero().squeeze(-1)
        bp, rp = c.box.data.root_link_pos_w[i], c.box_ref_pos_w[i]
        rec.append(torch.stack([env.episode_length_buf[i].float(), (rp[:, 2]-rz), (bp[:, 2]-rz),
                                torch.norm(bp[:, :2]-rp[:, :2], dim=-1), tilt(c, i), lowc(c, i)], -1).cpu())
    return out
cfg.terminations["box_lost"].func = lost_rec
env = ManagerBasedRlEnv(cfg=cfg, device="cuda:0")
w = RslRlVecEnvWrapper(env, clip_actions=load_rl_cfg("Boxcarry-G1-Teacher").clip_actions)
r = MjlabOnPolicyRunner(w, asdict(load_rl_cfg("Boxcarry-G1-Teacher")), None, "cuda:0")
r.load(CK); pol = r.get_inference_policy("cuda:0")
obs = w.get_observations()
maxz = torch.zeros(N, device="cuda:0"); ep_maxz = []
done_count = {}
for t in range(STEPS):
    with torch.no_grad():
        obs, rew, dones, extras = w.step(pol(obs))
    for k in env.termination_manager.active_terms:
        done_count[k] = done_count.get(k, 0) + int(env.termination_manager.get_term(k).sum())
a = torch.cat(rec).numpy() if rec else np.zeros((0, 6))
print("terminations over", STEPS, "steps x", N, "envs:", done_count)
print("box_lost events", len(a))
for j, k in enumerate(["episode step", "ref box z above rest", "box z above rest", "box-ref xy err", "box tilt rad", "lowest corner z"]):
    if len(a): print(f"{k}: p10 {np.percentile(a[:,j],10):.3f} median {np.median(a[:,j]):.3f} p90 {np.percentile(a[:,j],90):.3f}")
if len(a):
    print("frac box_lost with box z > 0.05 above rest:", float((a[:,2] > 0.05).mean()))
    print("frac box_lost with ref box z > 0.40:", float((a[:,1] > 0.40).mean()), " xy err > 0.3:", float((a[:,3] > 0.3).mean()))

if len(a):
    print("frac box_lost with lowest corner > 0.02 m (off floor):", float((a[:,5] > 0.02).mean()))
    print("frac box_lost with tilt > 0.3 rad:", float((a[:,4] > 0.3).mean()))
