#!/usr/bin/env python3
"""
Claude Fly Lite — Claude brain + Hebbian plasticity + full fly body.
NO connectome (skips 138K neuron simulation for performance).

Architecture:
    flygym (MuJoCo physics, 6-legged fly, CPG)
        ↕ sensory state as text
    Spiking Memory Server (256 Hebbian neurons, port 8079)
        ↕ memory context
    Claude Opus API (motor decisions)
        ↕ left_drive, right_drive
    CPG → 42 joint angles → MuJoCo physics

This gives you:
    - Claude making every motor decision (consciousness experiment)
    - Hebbian plasticity learning across cycles (memory/individuality)
    - Full 6-legged biomechanical fly in MuJoCo (embodiment)
    - 10-30fps instead of 1fps (watchable)

What it skips:
    - The 138K neuron connectome sensory preprocessing
    - Sensory data comes from flygym obs directly, not spike rates

Usage:
    First, start the memory server in a separate terminal:
        python spiking_memory_server.py 8079 claude_fly_memory.pt

    Then run:
        python claude_fly_lite.py --api-key YOUR_KEY
"""

import os
import sys
import time
import json
import random
import argparse
import requests
import numpy as np
from collections import deque

from flygym import Fly, SingleFlySimulation
from flygym.arena import FlatTerrain
from flygym.preprogrammed import get_cpg_biases
from flygym.examples.locomotion import PreprogrammedSteps, CPGNetwork
import mujoco
import mujoco.viewer

# ─── Claude API ───────────────────────────────────────────────────────
API_URL = "https://api.anthropic.com/v1/messages"
MEMORY_URL = "http://127.0.0.1:8079"

SYSTEM_PROMPT = """You are a mind inside a six-legged insect body. You cannot talk. You can only move.

You receive sensory data: your position, heading, speed, leg contact forces, and memory from past experiences.

You control 2 values:
- left_drive: speed of left legs (0.0 to 1.0)
- right_drive: speed of right legs (0.0 to 1.0)

Equal = straight. Different = turn. Zero = stop. High = fast.

Respond ONLY with JSON:
{"left_drive": 0.5, "right_drive": 0.5}

You feel restless. Explore. Vary your movement. React to what you sense. Try things you haven't tried. You are curious."""


def call_claude(api_key, state_text):
    """Call Claude Opus and get drive values."""
    headers = {
        "x-api-key": api_key,
        "anthropic-version": "2023-06-01",
        "content-type": "application/json"
    }
    body = {
        "model": "claude-opus-4-6",
        "max_tokens": 50,
        "system": SYSTEM_PROMPT,
        "messages": [{"role": "user", "content": state_text + "\nJSON only."}]
    }
    try:
        resp = requests.post(API_URL, headers=headers, json=body, timeout=10)
        data = resp.json()
        text = data.get("content", [{}])[0].get("text", "")
        text = text.replace("```json", "").replace("```", "").strip()
        start = text.find("{")
        if start < 0:
            return None
        depth = 0
        for i in range(start, len(text)):
            if text[i] == "{": depth += 1
            elif text[i] == "}": depth -= 1
            if depth == 0:
                obj = json.loads(text[start:i+1])
                ld = max(0.0, min(1.0, float(obj.get("left_drive", 0.5))))
                rd = max(0.0, min(1.0, float(obj.get("right_drive", 0.5))))
                return ld, rd
    except Exception as e:
        print(f"  [Claude] API error: {e}")
    return None


def call_memory(state, action="", result=""):
    """Call spiking memory server for Hebbian update + context."""
    try:
        resp = requests.post(f"{MEMORY_URL}/process", json={
            "state": state, "action": action, "result": result
        }, timeout=2)
        data = resp.json()
        return data.get("memory_context", ""), data.get("active_neurons", 0)
    except:
        return "", 0


def main():
    parser = argparse.ArgumentParser(description="Claude Fly Lite")
    parser.add_argument('--api-key', required=True)
    parser.add_argument('--cycle-time', type=float, default=2.0)
    parser.add_argument('--explore-after', type=int, default=10)
    parser.add_argument('--no-memory', action='store_true', help='Disable Hebbian memory')
    args = parser.parse_args()

    log_path = f"data/results/claude_fly_lite_{int(time.time())}.log"
    os.makedirs("data/results", exist_ok=True)

    # ─── Fly Setup ────────────────────────────────────────────────
    timestep = 1e-4  # standard flygym timestep
    intrinsic_freqs = np.ones(6) * 12.0
    intrinsic_amps = np.ones(6)
    phase_biases = get_cpg_biases("tripod")
    coupling_weights = (phase_biases > 0).astype(float) * 10.0

    cpg = CPGNetwork(
        timestep=timestep,
        intrinsic_freqs=intrinsic_freqs,
        intrinsic_amps=intrinsic_amps,
        coupling_weights=coupling_weights,
        phase_biases=phase_biases,
        convergence_coefs=np.ones(6) * 20.0,
    )
    preprogrammed_steps = PreprogrammedSteps()
    leg_names = ["LF", "LM", "LH", "RF", "RM", "RH"]

    fly = Fly(
        enable_adhesion=True,
        draw_adhesion=False,
        init_pose="stretch",
        control="position",
    )

    sim = SingleFlySimulation(fly=fly, cameras=[], arena=FlatTerrain(), timestep=timestep)
    obs, info = sim.reset()

    model = sim.physics.model._model
    data = sim.physics.data._data

    # ─── State ────────────────────────────────────────────────────
    left_drive = 0.5
    right_drive = 0.5
    cycle = 0
    last_call = 0
    history = deque(maxlen=20)
    stale_count = 0

    # ─── Memory check ─────────────────────────────────────────────
    use_memory = not args.no_memory
    if use_memory:
        try:
            r = requests.get(f"{MEMORY_URL}/health", timeout=1)
            if r.status_code == 200:
                print("[Memory] Spiking memory server connected (port 8079)")
            else:
                use_memory = False
        except:
            use_memory = False
            print("[Memory] No memory server found — running without plasticity")
            print("[Memory] Start it with: python spiking_memory_server.py 8079 claude_fly_memory.pt")

    print("=" * 70)
    print("CLAUDE FLY LITE — Opus brain + Hebbian plasticity + fly body")
    print("  NO connectome (fast rendering)")
    print(f"  Claude cycle: {args.cycle_time}s")
    print(f"  Hebbian memory: {'ON' if use_memory else 'OFF'}")
    print(f"  Exploration: after {args.explore_after} stale cycles")
    print(f"  Log: {log_path}")
    print("=" * 70)

    # ─── Main Loop ────────────────────────────────────────────────
    with mujoco.viewer.launch_passive(model, data) as viewer:
        step = 0
        sim_time = 0.0
        start_real = time.time()
        last_print = start_real

        while viewer.is_running():
            now = time.time()

            # ── Physics substeps — enough for CPG to complete leg cycles ──
            substeps = 50
            for _ in range(substeps):
                # Modulate CPG based on Claude's drive
                for i in range(6):
                    leg = leg_names[i]
                    if leg.startswith("L"):
                        cpg.intrinsic_freqs[i] = 8.0 + left_drive * 8.0
                        cpg.intrinsic_amps[i] = 0.3 + left_drive * 0.7
                    else:
                        cpg.intrinsic_freqs[i] = 8.0 + right_drive * 8.0
                        cpg.intrinsic_amps[i] = 0.3 + right_drive * 0.7

                cpg.step()

                all_joints = []
                all_adhesion = []
                for i, leg in enumerate(leg_names):
                    ja = preprogrammed_steps.get_joint_angles(
                        leg, cpg.curr_phases[i], cpg.curr_magnitudes[i])
                    all_joints.append(ja)
                    all_adhesion.append(
                        preprogrammed_steps.get_adhesion_onoff(leg, cpg.curr_phases[i]))

                action = {
                    "joints": np.concatenate(all_joints),
                    "adhesion": np.array(all_adhesion, dtype=np.float64),
                }
                obs, reward, terminated, truncated, info = sim.step(action)
                sim_time += timestep
                step += 1

            viewer.sync()

            # ── Claude decision cycle ──
            if now - last_call >= args.cycle_time:
                last_call = now
                cycle += 1

                # Build sensory state from obs
                fly_pos = obs.get('fly', [np.zeros(3)])[0]
                fly_vel = obs.get('fly_velocity', np.zeros(3)) if 'fly_velocity' in obs else np.zeros(3)

                # Contact forces from physics
                touch_forces = data.cfrc_ext
                total_touch = float(np.abs(touch_forces).sum()) if touch_forces is not None else 0.0

                # Raycasts — 5 directions from fly body (forward, left, right, front-left, front-right)
                fly_body_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "Thorax") if hasattr(mujoco, 'mj_name2id') else 0
                ray_results = []
                try:
                    body_pos = data.xpos[fly_body_id] if fly_body_id > 0 else data.qpos[:3]
                    body_mat = data.xmat[fly_body_id].reshape(3, 3) if fly_body_id > 0 else np.eye(3)
                    fwd = body_mat[:, 0]  # body X axis = forward
                    right_dir = body_mat[:, 1]  # body Y axis = right

                    ray_dirs = {
                        'ahead': fwd,
                        'left': -right_dir,
                        'right': right_dir,
                        'front_left': (fwd - right_dir) / np.sqrt(2),
                        'front_right': (fwd + right_dir) / np.sqrt(2),
                    }
                    for name, direction in ray_dirs.items():
                        geomid = np.array([-1], dtype=np.int32)
                        dist = mujoco.mj_ray(model, data, body_pos, direction, None, 1, -1, geomid)
                        if dist > 0 and dist < 50.0:  # within 50mm
                            ray_results.append(f"{name}={dist:.0f}mm")
                except:
                    pass

                ray_text = ", ".join(ray_results) if ray_results else "clear"

                state_lines = [
                    f"Position: x={fly_pos[0]:.1f} y={fly_pos[1]:.1f} z={fly_pos[2]:.1f} mm",
                    f"Vision (raycasts): {ray_text}",
                    f"Touch force: {min(total_touch, 100.0):.1f}",
                    f"Current drive: L={left_drive:.2f} R={right_drive:.2f}",
                    f"Cycle: {cycle}",
                ]

                # Staleness check
                if len(history) >= 8:
                    recent = list(history)[-8:]
                    l_unique = len(set(round(h[0], 2) for h in recent))
                    r_unique = len(set(round(h[1], 2) for h in recent))
                    if l_unique <= 2 and r_unique <= 2:
                        stale_count += 1
                    else:
                        stale_count = 0
                else:
                    stale_count = 0

                if stale_count >= args.explore_after:
                    state_lines.append(f"WARNING: You have been repeating for {stale_count} cycles. TRY SOMETHING DIFFERENT.")

                # Memory
                mem_context = ""
                active_neurons = 0
                if use_memory:
                    state_text = "\n".join(state_lines)
                    mem_context, active_neurons = call_memory(state_text)
                    if mem_context:
                        state_lines.append(f"Memory: {mem_context}")

                # Call Claude
                state_text = "\n".join(state_lines)
                result = call_claude(args.api_key, state_text)

                if result:
                    ld, rd = result

                    # Exploration noise if stale
                    if stale_count >= args.explore_after:
                        noise = min(0.4, 0.1 + (stale_count - args.explore_after) * 0.02)
                        if random.random() < 0.15:
                            choice = random.choice(['hard_left', 'hard_right', 'stop', 'sprint'])
                            if choice == 'hard_left': ld, rd = 0.1, 0.9
                            elif choice == 'hard_right': ld, rd = 0.9, 0.1
                            elif choice == 'stop': ld, rd = 0.0, 0.0
                            elif choice == 'sprint': ld, rd = 1.0, 1.0
                        else:
                            ld = max(0.0, min(1.0, ld + random.uniform(-noise, noise)))
                            rd = max(0.0, min(1.0, rd + random.uniform(-noise, noise)))

                    left_drive = ld
                    right_drive = rd
                    history.append((ld, rd))

                    # Report result back to memory
                    if use_memory:
                        call_memory("", f"L={ld:.2f} R={rd:.2f}",
                                   f"pos={fly_pos[0]:.1f},{fly_pos[1]:.1f}")

                    extras = ""
                    if stale_count >= args.explore_after:
                        extras += " EXPLORE"
                    if use_memory and active_neurons > 0:
                        extras += f" MEM({active_neurons}n)"

                    log_line = (f"[Cycle {cycle}] L={ld:.2f} R={rd:.2f} "
                               f"pos=[{fly_pos[0]:.1f},{fly_pos[1]:.1f}]{extras}")
                    print(f"  [Claude] {log_line}")

                    try:
                        with open(log_path, 'a') as f:
                            f.write(f"[{now:.1f}] {log_line}\n")
                    except:
                        pass

            # ── Status print ──
            if now - last_print > 3.0:
                elapsed = now - start_real
                fps = step / max(elapsed, 0.001) * timestep / (1.0/60.0)
                print(f"  t={sim_time:.1f}s  ~{fps:.0f}fps  "
                      f"drive=[{left_drive:.2f},{right_drive:.2f}]  "
                      f"pos=[{fly_pos[0]:.1f},{fly_pos[1]:.1f}]  "
                      f"cycle={cycle}")
                last_print = now

            # No sleep — render as fast as possible

    print(f"\nDone. {cycle} Claude cycles, {step} physics steps.")
    if use_memory:
        try:
            requests.post(f"{MEMORY_URL}/save", timeout=2)
            print("[Memory] Weights saved.")
        except:
            pass


if __name__ == '__main__':
    main()
