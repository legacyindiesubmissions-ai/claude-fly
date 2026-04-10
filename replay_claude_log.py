#!/usr/bin/env python3
"""
Replay Claude's drive decisions from a log file as a smooth fly animation.
No API calls. No connectome. Just the fly body executing Claude's recorded commands
at full rendering speed.

Usage:
    python replay_claude_log.py data/results/claude_fly_1775808822.log
    python replay_claude_log.py data/results/claude_fly_1775808822.log --speed 4.0
"""

import sys
import re
import time
import numpy as np
import mujoco
import mujoco.viewer

from flygym import Fly, SingleFlySimulation
from flygym.arena import FlatTerrain
from flygym.preprogrammed import get_cpg_biases
from flygym.examples.locomotion import PreprogrammedSteps, CPGNetwork

# Full arena with labeled zones
sys.path.insert(0, '.')
from looming_arena import LoomingArena
from gustatory import TasteZone
from olfactory import OdorSource


def parse_log(path):
    """Parse a claude_fly log into a list of (cycle, left, right, extras)."""
    entries = []
    with open(path) as f:
        for line in f:
            m = re.match(r'\[[\d.]+\] \[Cycle (\d+)\] L=([\d.]+) R=([\d.]+)(.*)', line.strip())
            if m:
                cycle = int(m.group(1))
                left = float(m.group(2))
                right = float(m.group(3))
                extras = m.group(4).strip()
                entries.append((cycle, left, right, extras))
    return entries


def main():
    if len(sys.argv) < 2:
        print("Usage: python replay_claude_log.py <logfile> [--speed N]")
        sys.exit(1)

    log_path = sys.argv[1]
    speed = 1.0
    highlights_mode = False
    start_cycle = 0
    end_cycle = 999999
    for i, arg in enumerate(sys.argv):
        if arg == '--speed' and i + 1 < len(sys.argv):
            speed = float(sys.argv[i + 1])
        if arg == '--start' and i + 1 < len(sys.argv):
            start_cycle = int(sys.argv[i + 1])
        if arg == '--end' and i + 1 < len(sys.argv):
            end_cycle = int(sys.argv[i + 1])
        if arg == '--highlights':
            highlights_mode = True

    all_entries = parse_log(log_path)
    if not all_entries:
        print(f"No entries found in {log_path}")
        sys.exit(1)

    if highlights_mode:
        # Auto-pick the best moments: first walk, first threat, recovery from flip
        highlight_ranges = [
            (1, 35, "WALKING — Claude's first steps"),
            (55, 75, "THREAT — reacting to looming predator"),
            (2370, 2410, "RECOVERY — flipping back upright and walking"),
        ]
        entries = []
        for rng_start, rng_end, label in highlight_ranges:
            chunk = [e for e in all_entries if rng_start <= e[0] <= rng_end]
            if chunk:
                # Insert a label marker
                entries.append((chunk[0][0], chunk[0][1], chunk[0][2],
                               f"=== {label} ==="))
                entries.extend(chunk)
        if not entries:
            print("No highlight cycles found")
            sys.exit(1)
        print(f"Highlights mode: {len(entries)} cycles across {len(highlight_ranges)} segments")
    else:
        # Filter to cycle range
        entries = [e for e in all_entries if start_cycle <= e[0] <= end_cycle]
        if not entries:
            print(f"No entries in cycle range {start_cycle}-{end_cycle}")
            sys.exit(1)

    print(f"Loaded {len(entries)} Claude decisions (cycles {entries[0][0]}-{entries[-1][0]}) from {log_path}")
    print(f"Playback speed: {speed}x")

    # ─── Fly Setup ────────────────────────────────────────────────
    timestep = 1e-4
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

    # Full arena with labeled zones (AZUCAR, VENENO, COMIDA, PELIGRO)
    taste_zones = [
        TasteZone(center=[15.0, 5.0], radius=8.0, taste='sugar', label='sugar_patch'),
        TasteZone(center=[20.0, -10.0], radius=6.0, taste='bitter', label='bitter_patch'),
    ]
    odor_sources = [
        OdorSource(position=[25.0, 10.0, 1.0], odor_type='attractive', label='food'),
        OdorSource(position=[-15.0, -12.0, 1.0], odor_type='repulsive', label='geosmin'),
    ]
    arena = LoomingArena(
        ball_radius=6.0, approach_speed=15.0, start_distance=80.0,
        ball_height=1.5, taste_zones=taste_zones, odor_sources=odor_sources,
        ground_size=100,
    )
    sim = SingleFlySimulation(fly=fly, cameras=[], arena=arena, timestep=timestep)
    obs, info = sim.reset()

    model_ptr = sim.physics.model._model
    data_ptr = sim.physics.data._data

    # ─── Replay ───────────────────────────────────────────────────
    left_drive = 0.5
    right_drive = 0.5
    entry_idx = 0
    steps_per_decision = int(2.0 / timestep)  # ~2 sec worth of physics per Claude cycle
    steps_in_cycle = 0
    substeps_per_frame = 100  # enough for smooth leg movement

    print()
    print("=" * 70)
    print("CLAUDE FLY v3 — Opus brain in full FlyWire connectome body")
    print("  Brain: 138K neurons (sensory processing) + Claude Opus (decisions)")
    print(f"  Claude cycles: {len(entries)} recorded decisions")
    print(f"  Playback speed: {speed}x")
    print(f"  Log: {log_path}")
    print("=" * 70)
    print()

    with mujoco.viewer.launch_passive(model_ptr, data_ptr) as viewer:
        viewer.cam.distance = 30.0
        viewer.cam.elevation = -25.0

        # Show arena labels (AZUCAR, VENENO, COMIDA, PELIGRO)
        viewer.opt.label = mujoco.mjtLabel.mjLABEL_SITE
        for g in range(3):
            viewer.opt.sitegroup[g] = 0
        viewer.opt.sitegroup[4] = 1

        step = 0
        start_real = time.time()
        last_print = start_real

        while viewer.is_running() and entry_idx < len(entries):
            frame_start = time.time()

            # Apply current drive to CPG
            for _ in range(substeps_per_frame):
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
                try:
                    obs, reward, terminated, truncated, info = sim.step(action)
                except Exception:
                    # Physics went unstable — reset drives and skip
                    left_drive = 0.3
                    right_drive = 0.3
                    mujoco.mj_resetData(model_ptr, data_ptr)
                    obs, info = sim.reset()
                    print("  [RESET] Physics unstable — resetting")
                    break
                step += 1
                steps_in_cycle += 1

            # Camera follows fly
            fly_pos = data_ptr.qpos[:3]
            viewer.cam.lookat[:] = 0.95 * viewer.cam.lookat + 0.05 * fly_pos

            viewer.sync()

            # Advance to next Claude decision
            if steps_in_cycle >= steps_per_decision / speed:
                steps_in_cycle = 0
                cycle, left_drive, right_drive, extras = entries[entry_idx]

                # Scale drives down to prevent physics instability
                # Original runs had connectome + bridge stabilization we don't have
                left_drive = left_drive * 0.5
                right_drive = right_drive * 0.5

                entry_idx += 1

                tag = f"[Cycle {cycle}] L={left_drive:.2f} R={right_drive:.2f}"
                if extras:
                    tag += f" {extras}"
                print(f"  [Claude] {tag}")

            # Status
            now = time.time()
            if now - last_print > 5.0:
                elapsed = now - start_real
                pct = entry_idx / len(entries) * 100
                print(f"  t={entry_idx * 2.0:.0f}s  drive=[{left_drive:.2f},{right_drive:.2f}]  "
                      f"pos=[{fly_pos[0]:.1f},{fly_pos[1]:.1f}]  "
                      f"cycle={entry_idx}/{len(entries)}")
                last_print = now

            # Target ~30fps
            elapsed_frame = time.time() - frame_start
            sleep_time = max(0, 1.0/30.0 - elapsed_frame)
            if sleep_time > 0:
                time.sleep(sleep_time)

        print()
        if entry_idx >= len(entries):
            print(f"Replay complete. All {len(entries)} Claude decisions played back.")
        else:
            print(f"Stopped at cycle {entry_idx}/{len(entries)}.")

        # Keep viewer open after replay
        while viewer.is_running():
            viewer.sync()
            time.sleep(0.05)


if __name__ == '__main__':
    main()
