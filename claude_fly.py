#!/usr/bin/env python3
"""
Claude Fly — Opus brain overriding the DN drive decision in the full
FlyWire connectome simulation.

EVERYTHING stays intact from fly_embodied.py:
- Full 138K neuron connectome (sensory processing)
- Visual system (compound eyes → connectome visual pathway)
- Somatosensory system
- Gustatory system
- Olfactory system
- NeuroMechFly body (87 joints, 6 legs)
- MuJoCo physics + viewer

The ONLY change: at the drive decision point (line 750 in fly_embodied.py),
instead of using bridge.compute_drive() from DN spike rates, we ask Claude
what to do based on the sensory state.

The connectome brain still runs — it processes vision, smell, taste, touch.
Claude just overrides the final motor decision.

v2: Exploration forcing + periodic threat injection.
- Detects stale patterns (low variance over N cycles)
- Injects noise to break out of ruts
- Periodically spikes threat to simulate looming predator
- Tells Claude when it's been doing the same thing too long

Usage:
    python claude_fly.py --api-key YOUR_KEY
    python claude_fly.py --api-key YOUR_KEY --visual --gustatory --olfactory
    python claude_fly.py --api-key YOUR_KEY --explore-after 15 --threat-every 60
"""

import os
import sys
import time
import json
import random
import requests
import argparse
import numpy as np
from collections import deque

# Inject this before fly_embodied imports
# We monkey-patch BrainBodyBridge.compute_drive to call Claude instead

API_URL = "https://api.anthropic.com/v1/messages"
CLAUDE_API_KEY = None

SYSTEM_PROMPT = """You are a mind receiving sensory data from a six-legged insect body. You cannot talk. You can only move.

You receive: behavioral mode (walking/escape/grooming/feeding), sensory signals (visual threat, smell direction, taste, touch), and your current movement.

You control 2 values:
- left_drive: speed of left legs (0.0 to 1.0)
- right_drive: speed of right legs (0.0 to 1.0)

Equal = straight. Different = turn. Zero = stop. High = fast.

Respond ONLY with JSON:
{"left_drive": 0.5, "right_drive": 0.5}

You feel restless. Explore. Vary your movement. React to what you sense. Try things you haven't tried. Change direction sometimes. Speed up, slow down, stop, sprint. You are curious."""

# Store state for Claude's context
_claude_state = {
    'cycle': 0,
    'last_call': 0,
    'call_interval': 3.0,  # seconds between Claude calls
    'left_drive': 0.5,
    'right_drive': 0.5,
    'log_path': None,
    # Exploration forcing
    'history': deque(maxlen=30),  # last 30 drive pairs
    'stale_count': 0,            # how many cycles the pattern has been stale
    'explore_after': 15,         # cycles of staleness before forcing exploration
    'explore_noise': 0.0,        # current noise level (ramps up with staleness)
    # Threat injection
    'threat_every': 60,          # cycles between threat spikes
    'threat_duration': 5,        # cycles the threat stays active
    'threat_active': False,
    'threat_start_cycle': 0,
    'threat_side': 0.0,          # -1 = left, +1 = right
}


def detect_staleness():
    """Check if recent drive history shows a repetitive pattern."""
    history = _claude_state['history']
    if len(history) < 10:
        return False

    # Check variance of recent drives
    recent = list(history)[-10:]
    lefts = [h[0] for h in recent]
    rights = [h[1] for h in recent]

    # If both channels have low variance, pattern is stale
    l_var = np.var(lefts)
    r_var = np.var(rights)

    # Also check if it's just alternating between two values
    l_unique = len(set(round(l, 2) for l in lefts))
    r_unique = len(set(round(r, 2) for r in rights))

    # Stale if: low variance OR only 2 unique values (ping-pong)
    return (l_var < 0.01 and r_var < 0.01) or (l_unique <= 2 and r_unique <= 2)


def inject_exploration(left, right):
    """Add noise to break out of a stale pattern. Noise ramps with staleness."""
    noise = _claude_state['explore_noise']
    if noise <= 0:
        return left, right

    # Random perturbation scaled by noise level
    l_noise = random.uniform(-noise, noise)
    r_noise = random.uniform(-noise, noise)

    # Occasionally do something dramatic
    if random.random() < 0.15:
        # Hard turn or stop or sprint
        choice = random.choice(['hard_left', 'hard_right', 'stop', 'sprint', 'reverse'])
        if choice == 'hard_left':
            left, right = 0.1, 0.9
        elif choice == 'hard_right':
            left, right = 0.9, 0.1
        elif choice == 'stop':
            left, right = 0.0, 0.0
        elif choice == 'sprint':
            left, right = 1.0, 1.0
        elif choice == 'reverse':
            left, right = right, left  # swap
        return left, right

    left = max(0.0, min(1.0, left + l_noise))
    right = max(0.0, min(1.0, right + r_noise))
    return left, right


def call_claude(state_text):
    """Call Claude Opus and get drive values."""
    global CLAUDE_API_KEY
    if not CLAUDE_API_KEY:
        return None

    headers = {
        "x-api-key": CLAUDE_API_KEY,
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


def patched_compute_drive(bridge_self, dt=0.01):
    """
    Replacement for BrainBodyBridge.compute_drive().

    The original reads DN firing rates and computes drive.
    This version calls Claude every N seconds, uses DN rates as context.
    Between Claude calls, uses the last Claude decision.

    v2: Detects stale patterns and forces exploration.
    """
    now = time.time()

    # Always compute the original drive for context
    d = bridge_self.decoder

    # Check for threat injection
    cycle = _claude_state['cycle']
    threat_every = _claude_state['threat_every']
    threat_dur = _claude_state['threat_duration']

    if threat_every > 0 and cycle > 0 and cycle % threat_every == 0 and not _claude_state['threat_active']:
        _claude_state['threat_active'] = True
        _claude_state['threat_start_cycle'] = cycle
        _claude_state['threat_side'] = random.choice([-0.8, 0.8])
        print(f"  [THREAT] Injecting threat from {'LEFT' if _claude_state['threat_side'] < 0 else 'RIGHT'}!")

    if _claude_state['threat_active']:
        elapsed = cycle - _claude_state['threat_start_cycle']
        if elapsed >= threat_dur:
            _claude_state['threat_active'] = False
            bridge_self.visual_threat_bias = 0.0
            print(f"  [THREAT] Threat cleared.")
        else:
            # Ramp threat up then down
            intensity = 1.0 - abs(elapsed - threat_dur / 2) / (threat_dur / 2)
            bridge_self.visual_threat_bias = _claude_state['threat_side'] * intensity

    # Upside-down detection: if tactile force is very low and drives are high,
    # the legs are in the air (no ground contact). Also track consecutive
    # low-contact cycles to confirm it's not just a momentary jump.
    is_flipped = False
    touch = bridge_self.tactile_force
    drives_high = (_claude_state['left_drive'] + _claude_state['right_drive']) > 0.8
    no_ground = touch < 0.15

    if no_ground and drives_high and _claude_state['cycle'] > 20:
        _claude_state.setdefault('no_contact_count', 0)
        _claude_state['no_contact_count'] += 1
    else:
        _claude_state['no_contact_count'] = 0

    # 10+ cycles of no ground contact while driving hard = flipped
    if _claude_state.get('no_contact_count', 0) >= 10:
        is_flipped = True

    # Build sensory context from the bridge state
    state_lines = [
        f"Mode: {bridge_self.mode}",
        f"Visual threat: {bridge_self.visual_threat_bias:.2f} (-1=left, +1=right)",
        f"Tactile force: {bridge_self.tactile_force:.2f}",
        f"Sound bias: {bridge_self.sound_orientation_bias:.2f}",
        f"Bitter taste: {bridge_self.bitter_active}",
        f"Smell attraction: {bridge_self.olfactory_attraction_bias:.2f}",
        f"Smell repulsive: {bridge_self.olfactory_repulsive}",
        f"Current drive: L={_claude_state['left_drive']:.2f} R={_claude_state['right_drive']:.2f}",
    ]

    if is_flipped:
        state_lines.append("WARNING: YOU ARE UPSIDE DOWN. Your legs are in the air. High drive will NOT help. Try minimal asymmetric movements to rock and flip over.")

    # Get some DN rates for context
    try:
        p9_l = d.get_normalized('P9_left')
        p9_r = d.get_normalized('P9_right')
        gf_l = d.get_normalized('GF_left')
        gf_r = d.get_normalized('GF_right')
        state_lines.append(f"Brain P9 (walk signal): L={p9_l:.2f} R={p9_r:.2f}")
        state_lines.append(f"Brain GF (escape signal): L={gf_l:.2f} R={gf_r:.2f}")
    except:
        pass

    # Staleness detection
    stale = detect_staleness()
    if stale:
        _claude_state['stale_count'] += 1
        # Ramp noise: starts at 0.1 after explore_after cycles, maxes at 0.4
        if _claude_state['stale_count'] >= _claude_state['explore_after']:
            overshoot = _claude_state['stale_count'] - _claude_state['explore_after']
            _claude_state['explore_noise'] = min(0.4, 0.1 + overshoot * 0.02)
            state_lines.append(f"WARNING: You have been repeating the same pattern for {_claude_state['stale_count']} cycles. TRY SOMETHING DIFFERENT.")
    else:
        if _claude_state['stale_count'] > 0:
            print(f"  [EXPLORE] Pattern broken after {_claude_state['stale_count']} stale cycles")
        _claude_state['stale_count'] = 0
        _claude_state['explore_noise'] = 0.0

    # Call Claude on interval
    if now - _claude_state['last_call'] >= _claude_state['call_interval']:
        _claude_state['last_call'] = now
        _claude_state['cycle'] += 1

        state_text = "\n".join(state_lines)
        result = call_claude(state_text)

        if result:
            ld, rd = result

            # Apply exploration noise if pattern is stale
            if _claude_state['explore_noise'] > 0:
                ld, rd = inject_exploration(ld, rd)

            # Cap drives when flipped — thrashing at full power won't help
            if is_flipped:
                ld = min(ld, 0.3)
                rd = min(rd, 0.3)

            _claude_state['left_drive'] = ld
            _claude_state['right_drive'] = rd
            _claude_state['history'].append((ld, rd))

            extras = ""
            if is_flipped:
                extras += f" FLIPPED(no_contact={_claude_state.get('no_contact_count', 0)})"
            if _claude_state['explore_noise'] > 0:
                extras += f" EXPLORE(noise={_claude_state['explore_noise']:.2f})"
            if _claude_state['threat_active']:
                extras += f" THREAT({_claude_state['threat_side']:+.1f})"

            log_line = (f"[Cycle {_claude_state['cycle']}] "
                       f"L={ld:.2f} R={rd:.2f} "
                       f"mode={bridge_self.mode} "
                       f"threat={bridge_self.visual_threat_bias:.2f}"
                       f"{extras}")
            print(f"  [Claude] {log_line}")

            if _claude_state['log_path']:
                try:
                    with open(_claude_state['log_path'], 'a') as f:
                        f.write(f"[{now:.1f}] {log_line}\n")
                except:
                    pass

    # Return drive as numpy array
    return np.array([_claude_state['left_drive'], _claude_state['right_drive']])


def main():
    global CLAUDE_API_KEY

    # Parse our args first, pass rest to fly_embodied
    parser = argparse.ArgumentParser(add_help=False)
    parser.add_argument('--api-key', required=True)
    parser.add_argument('--cycle-time', type=float, default=3.0)
    parser.add_argument('--explore-after', type=int, default=15,
                        help='Cycles of staleness before forcing exploration')
    parser.add_argument('--threat-every', type=int, default=60,
                        help='Cycles between threat injections (0=disable)')
    parser.add_argument('--threat-duration', type=int, default=5,
                        help='How many cycles each threat lasts')
    our_args, remaining = parser.parse_known_args()

    CLAUDE_API_KEY = our_args.api_key
    _claude_state['call_interval'] = our_args.cycle_time
    _claude_state['explore_after'] = our_args.explore_after
    _claude_state['threat_every'] = our_args.threat_every
    _claude_state['threat_duration'] = our_args.threat_duration
    _claude_state['log_path'] = f"data/results/claude_fly_{int(time.time())}.log"

    os.makedirs("data/results", exist_ok=True)

    # Monkey-patch the bridge BEFORE importing fly_embodied
    from brain_body_bridge import BrainBodyBridge
    BrainBodyBridge.compute_drive = patched_compute_drive

    print("=" * 70)
    print("CLAUDE FLY v3 — Opus brain in full FlyWire connectome body")
    print("  Brain: 138K neurons (sensory processing) + Claude Opus (decisions)")
    print(f"  Claude cycle: {our_args.cycle_time}s")
    print(f"  Exploration: after {our_args.explore_after} stale cycles")
    print(f"  Threat injection: every {our_args.threat_every} cycles "
          f"({our_args.threat_duration} cycle duration)")
    print(f"  Flip detection: ACTIVE (caps drives at 0.3 when upside down)")
    print(f"  Log: {_claude_state['log_path']}")
    print("=" * 70)

    # Now run fly_embodied with remaining args
    sys.argv = ['fly_embodied.py'] + remaining

    # Import and run main
    from fly_embodied import main as fly_main
    fly_main()


if __name__ == '__main__':
    main()
