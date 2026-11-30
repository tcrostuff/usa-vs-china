#!/usr/bin/env python3
"""
v2 Multi-Domain Real-Time Conventional Wargame Engine (USA vs. China, 2026 Data)
- Zero nukes (conventional weapons only)
- 5 INDEPENDENT simultaneous tactical decision heads every tick (Naval, Air Force,
  Long-Range Missiles, Submarines, Air-Defense Doctrine) -> real combined-arms warfare!
- Contested Central Strategic Zone (x = 1500..2500 km): hiding in the corner loses,
  forcing both AIs to fight logically with fighters, SAMs, ships, subs, and missiles.
- Large ~2.1M-parameter Residual Tactical Policy Network + Vectorized Multi-Env PPO
  designed to genuinely utilize a Google Colab Tesla T4 GPU (CUDA + AMP).
- 100% blind isolated training: each T4 loads ONLY its own country's 2026 JSON.
"""

import json
import math
import random
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
from torch.distributions import Categorical

MAP_W = 4000.0
MAP_H = 2400.0
ZONE_X1 = 1500.0
ZONE_X2 = 2500.0
DT_SEC = 15.0
MAX_TICKS = 360  # 90 minutes simulated real-time war

# 5 simultaneous multi-domain command heads (each AI outputs all 5 every tick)
HEAD_DIMS = [3, 3, 3, 3, 2]
HEAD_LABELS = {
    "NAVAL": ["HOLD_SCREEN", "PUSH_ZONE", "EVADE_BACK"],
    "AIR":   ["CAP_DEFEND", "HUNT_JETS", "STRIKE_SURFACE"],
    "MSL":   ["HOLD_FIRE", "STRIKE_FLEET", "SEAD_SAMS"],
    "SUB":   ["STEALTH_PATROL", "AMBUSH_CVN", "HUNT_DDGS"],
    "SAM":   ["SAVE_FOR_HVU", "FULL_UMBRELLA"],
}


@dataclass
class Unit:
    uid: str
    side: str          # "WEST" or "EAST"
    country: str
    utype: str         # "CVN", "DDG", "SUB", "FIGHTER", "ASBM", "SAM", "HIMARS_MLRS"
    x: float
    y: float
    speed_kmh: float
    weapon_range_km: float
    intercept_range_km: float
    radar_range_km: float
    stealth: float
    ammo: int
    max_ammo: int
    interceptors: int
    max_interceptors: int
    hits_to_kill: int
    hits_taken: int = 0
    cooldown: int = 0
    alive: bool = True
    weight: float = 1.0


@dataclass
class Missile:
    side: str
    country: str
    mtype: str         # "CRUISE", "ASBM", "AAM", "ROCKET"
    x: float
    y: float
    target_uid: str
    speed_kmh: float
    pk_base: float
    alive: bool = True
    trail: List[Tuple[float, float]] = field(default_factory=list)


class ResBlock(nn.Module):
    def __init__(self, dim: int):
        super().__init__()
        self.block = nn.Sequential(
            nn.LayerNorm(dim),
            nn.Linear(dim, dim),
            nn.GELU(),
            nn.Linear(dim, dim),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + self.block(x)


class MultiDomainTacticalNet(nn.Module):
    """
    ~2.1M-parameter Residual Actor-Critic Tactical Network (identical on both Colab T4 GPUs).
    Outputs 5 simultaneous multi-domain tactical commands (Naval, Air, Missiles, Subs, SAMs).
    """

    def __init__(self, obs_dim: int = 32, hidden: int = 512, num_blocks: int = 4):
        super().__init__()
        self.in_proj = nn.Sequential(nn.Linear(obs_dim, hidden), nn.GELU())
        self.blocks = nn.ModuleList([ResBlock(hidden) for _ in range(num_blocks)])
        self.norm = nn.LayerNorm(hidden)
        self.heads = nn.ModuleList([nn.Linear(hidden, d) for d in HEAD_DIMS])
        self.critic = nn.Linear(hidden, 1)

    def forward(self, x: torch.Tensor):
        h = self.in_proj(x)
        for blk in self.blocks:
            h = blk(h)
        h = self.norm(h)
        logits_list = [head(h) for head in self.heads]
        val = self.critic(h).squeeze(-1)
        return logits_list, val

    def act_batch(self, obs_np: np.ndarray, device: torch.device, deterministic: bool = False):
        obs_t = torch.as_tensor(obs_np, dtype=torch.float32, device=device)
        with torch.no_grad():
            logits_list, vals = self.forward(obs_t)
            acts = []
            logp_sum = torch.zeros(obs_t.shape[0], device=device)
            for lg in logits_list:
                dist = Categorical(logits=lg)
                a = torch.argmax(lg, dim=-1) if deterministic else dist.sample()
                logp_sum += dist.log_prob(a)
                acts.append(a)
            acts_t = torch.stack(acts, dim=-1)  # (B, 5)
        return acts_t.cpu().numpy(), logp_sum.cpu().numpy(), vals.cpu().numpy()


class MultiDomainWargameEnv:
    """
    Real-time multi-domain conventional war simulation (USA vs. China 2026 JSON data).
    - Pass east_json_path=None for 100% blind self-play on a single country's JSON.
    - Pass both JSON paths for the live USA vs. China battle.
    """

    def __init__(self, west_json_path: str, east_json_path: Optional[str] = None, seed: Optional[int] = None):
        self.west_data = json.load(open(west_json_path, encoding="utf-8"))
        self.east_data = (
            json.load(open(east_json_path, encoding="utf-8"))
            if east_json_path is not None
            else self.west_data
        )
        self.west_name = self.west_data["country"]
        self.east_name = self.east_data["country"]
        self.rng = random.Random(seed)
        self.obs_dim = 32
        self.reset(seed=seed)

    def _spawn_country_force(self, data: dict, side: str) -> List[Unit]:
        units: List[Unit] = []
        country = data["country"]
        u_map = {u["id"]: u for u in data["units"]}

        def sx(dist_from_edge: float) -> float:
            return dist_from_edge if side == "WEST" else (MAP_W - dist_from_edge)

        tag = f"{side}_{'US' if country == 'United States' else 'CN'}"

        if country == "United States":
            for i in range(2):
                u = u_map["us_cvn"]
                units.append(Unit(
                    uid=f"{tag}_CVN_{i}", side=side, country=country, utype="CVN",
                    x=sx(700.0), y=800.0 + i * 800.0,
                    speed_kmh=float(u["top_speed_kmh"]), weapon_range_km=0.0,
                    intercept_range_km=50.0, radar_range_km=480.0, stealth=0.0,
                    ammo=0, max_ammo=0, interceptors=58, max_interceptors=58,
                    hits_to_kill=6, weight=6.0,
                ))
            for i in range(8):
                u = u_map["us_ddg"]
                units.append(Unit(
                    uid=f"{tag}_DDG_{i}", side=side, country=country, utype="DDG",
                    x=sx(1050.0 + (i % 2) * 140.0), y=320.0 + i * 250.0,
                    speed_kmh=float(u["top_speed_kmh"]), weapon_range_km=2500.0,
                    intercept_range_km=460.0, radar_range_km=460.0, stealth=0.10,
                    ammo=36, max_ammo=36, interceptors=56, max_interceptors=56,
                    hits_to_kill=3, weight=3.0,
                ))
            for i in range(6):
                u = u_map["us_ssn"]
                units.append(Unit(
                    uid=f"{tag}_SUB_{i}", side=side, country=country, utype="SUB",
                    x=sx(1350.0), y=380.0 + i * 320.0,
                    speed_kmh=float(u["top_speed_kmh"]), weapon_range_km=2500.0,
                    intercept_range_km=0.0, radar_range_km=240.0, stealth=0.65,
                    ammo=12, max_ammo=12, interceptors=0, max_interceptors=0,
                    hits_to_kill=2, weight=2.5,
                ))
            for i in range(18):
                units.append(Unit(
                    uid=f"{tag}_JET_{i}", side=side, country=country, utype="FIGHTER",
                    x=sx(900.0 + (i % 3) * 110.0), y=260.0 + i * 108.0,
                    speed_kmh=1960.0, weapon_range_km=370.0,
                    intercept_range_km=160.0, radar_range_km=320.0, stealth=0.55,
                    ammo=6, max_ammo=6, interceptors=2, max_interceptors=2,
                    hits_to_kill=1, weight=1.5,
                ))
            for i in range(4):
                units.append(Unit(
                    uid=f"{tag}_SAM_{i}", side=side, country=country, utype="SAM",
                    x=sx(460.0), y=500.0 + i * 460.0,
                    speed_kmh=0.0, weapon_range_km=0.0, intercept_range_km=160.0,
                    radar_range_km=340.0, stealth=0.0, ammo=0, max_ammo=0,
                    interceptors=16, max_interceptors=16, hits_to_kill=1, weight=1.5,
                ))
            for i in range(4):
                units.append(Unit(
                    uid=f"{tag}_HIMARS_{i}", side=side, country=country, utype="HIMARS_MLRS",
                    x=sx(620.0), y=620.0 + i * 390.0,
                    speed_kmh=94.0, weapon_range_km=500.0, intercept_range_km=0.0,
                    radar_range_km=200.0, stealth=0.15, ammo=6, max_ammo=6,
                    interceptors=0, max_interceptors=0, hits_to_kill=1, weight=1.2,
                ))
        else:
            units.append(Unit(
                uid=f"{tag}_CV_0", side=side, country=country, utype="CVN",
                x=sx(700.0), y=1200.0, speed_kmh=56.0, weapon_range_km=0.0,
                intercept_range_km=40.0, radar_range_km=440.0, stealth=0.0,
                ammo=0, max_ammo=0, interceptors=40, max_interceptors=40,
                hits_to_kill=5, weight=5.5,
            ))
            for i in range(5):
                units.append(Unit(
                    uid=f"{tag}_DDG_{i}", side=side, country=country, utype="DDG",
                    x=sx(1050.0 + (i % 2) * 140.0), y=420.0 + i * 390.0,
                    speed_kmh=56.0, weapon_range_km=540.0, intercept_range_km=260.0,
                    radar_range_km=460.0, stealth=0.12, ammo=48, max_ammo=48,
                    interceptors=64, max_interceptors=64, hits_to_kill=3, weight=3.2,
                ))
            for i in range(6):
                units.append(Unit(
                    uid=f"{tag}_SUB_{i}", side=side, country=country, utype="SUB",
                    x=sx(1350.0), y=380.0 + i * 320.0,
                    speed_kmh=46.0, weapon_range_km=540.0, intercept_range_km=0.0,
                    radar_range_km=220.0, stealth=0.60, ammo=12, max_ammo=12,
                    interceptors=0, max_interceptors=0, hits_to_kill=2, weight=2.3,
                ))
            for i in range(14):
                units.append(Unit(
                    uid=f"{tag}_JET_{i}", side=side, country=country, utype="FIGHTER",
                    x=sx(900.0 + (i % 3) * 110.0), y=300.0 + i * 135.0,
                    speed_kmh=2130.0, weapon_range_km=200.0, intercept_range_km=200.0,
                    radar_range_km=310.0, stealth=0.50, ammo=6, max_ammo=6,
                    interceptors=2, max_interceptors=2, hits_to_kill=1, weight=1.5,
                ))
            for i in range(6):
                units.append(Unit(
                    uid=f"{tag}_ASBM_{i}", side=side, country=country, utype="ASBM",
                    x=sx(460.0), y=360.0 + i * 330.0,
                    speed_kmh=65.0, weapon_range_km=4000.0, intercept_range_km=0.0,
                    radar_range_km=280.0, stealth=0.20, ammo=8, max_ammo=8,
                    interceptors=0, max_interceptors=0, hits_to_kill=1, weight=2.8,
                ))
            for i in range(6):
                units.append(Unit(
                    uid=f"{tag}_SAM_{i}", side=side, country=country, utype="SAM",
                    x=sx(520.0), y=300.0 + i * 360.0,
                    speed_kmh=0.0, weapon_range_km=0.0, intercept_range_km=260.0,
                    radar_range_km=380.0, stealth=0.0, ammo=0, max_ammo=0,
                    interceptors=16, max_interceptors=16, hits_to_kill=1, weight=1.5,
                ))
            for i in range(6):
                units.append(Unit(
                    uid=f"{tag}_MLRS_{i}", side=side, country=country, utype="HIMARS_MLRS",
                    x=sx(620.0), y=420.0 + i * 310.0,
                    speed_kmh=76.0, weapon_range_km=500.0, intercept_range_km=0.0,
                    radar_range_km=200.0, stealth=0.10, ammo=8, max_ammo=8,
                    interceptors=0, max_interceptors=0, hits_to_kill=1, weight=1.3,
                ))
        return units

    def reset(self, seed: Optional[int] = None):
        if seed is not None:
            self.rng.seed(seed)
        self.tick = 0
        self.units: List[Unit] = (
            self._spawn_country_force(self.west_data, "WEST")
            + self._spawn_country_force(self.east_data, "EAST")
        )
        self.unit_map: Dict[str, Unit] = {u.uid: u for u in self.units}
        self.missiles: List[Missile] = []
        self.intercept_events: List[Tuple[float, float, str]] = []
        self.hit_events: List[Tuple[float, float, str]] = []
        self.zone_score = {"WEST": 0.0, "EAST": 0.0}  # First to 100 captures strategic zone!
        self.init_power = {
            "WEST": sum(u.weight for u in self.units if u.side == "WEST"),
            "EAST": sum(u.weight for u in self.units if u.side == "EAST"),
        }
        self.stats = {
            "missiles_fired": {"WEST": 0, "EAST": 0},
            "missiles_intercepted": {"WEST": 0, "EAST": 0},
            "hits_landed": {"WEST": 0, "EAST": 0},
            "jets_shot_down": {"WEST": 0, "EAST": 0},
        }
        return self.get_obs("WEST"), self.get_obs("EAST")

    def _power_ratio(self, side: str) -> float:
        cur = sum(u.weight for u in self.units if u.side == side and u.alive)
        return cur / max(1e-6, self.init_power[side])

    def _zone_presence(self, side: str) -> float:
        return sum(
            u.weight for u in self.units
            if u.side == side and u.alive and ZONE_X1 <= u.x <= ZONE_X2
            and u.utype in ("CVN", "DDG", "FIGHTER", "SUB")
        )

    def get_obs(self, side: str) -> np.ndarray:
        enemy = "EAST" if side == "WEST" else "WEST"
        my_u = [u for u in self.units if u.side == side and u.alive]
        en_u = [u for u in self.units if u.side == enemy and u.alive]
        types = ["CVN", "DDG", "SUB", "FIGHTER", "ASBM", "SAM", "HIMARS_MLRS"]
        my_c = [sum(1 for u in my_u if u.utype == t) / 20.0 for t in types]
        en_c = [sum(1 for u in en_u if u.utype == t) / 20.0 for t in types]
        my_ammo = sum(u.ammo for u in my_u) / max(1, sum(u.max_ammo for u in self.units if u.side == side))
        my_int = sum(u.interceptors for u in my_u) / max(1, sum(u.max_interceptors for u in self.units if u.side == side))
        en_ammo = sum(u.ammo for u in en_u) / max(1, sum(u.max_ammo for u in self.units if u.side == enemy))
        inc_m = sum(1 for m in self.missiles if m.alive and m.side == enemy) / 30.0
        inc_asbm = sum(1 for m in self.missiles if m.alive and m.side == enemy and m.mtype == "ASBM") / 12.0
        out_m = sum(1 for m in self.missiles if m.alive and m.side == side) / 30.0
        my_x = (np.mean([u.x for u in my_u]) / MAP_W) if my_u else 0.0
        en_x = (np.mean([u.x for u in en_u]) / MAP_W) if en_u else 0.0
        my_jets_x = (np.mean([u.x for u in my_u if u.utype == "FIGHTER"]) / MAP_W) if any(u.utype == "FIGHTER" for u in my_u) else my_x
        en_jets_x = (np.mean([u.x for u in en_u if u.utype == "FIGHTER"]) / MAP_W) if any(u.utype == "FIGHTER" for u in en_u) else en_x
        my_cvn_hp = sum(u.hits_to_kill - u.hits_taken for u in my_u if u.utype == "CVN") / 12.0
        en_cvn_hp = sum(u.hits_to_kill - u.hits_taken for u in en_u if u.utype == "CVN") / 12.0

        obs = my_c + en_c + [
            self._power_ratio(side),
            self._power_ratio(enemy),
            self.zone_score[side] / 100.0,
            self.zone_score[enemy] / 100.0,
            self._zone_presence(side) / 30.0,
            self._zone_presence(enemy) / 30.0,
            my_ammo,
            my_int,
            en_ammo,
            min(1.0, inc_m),
            min(1.0, inc_asbm),
            min(1.0, out_m),
            abs(en_x - my_x),
            abs(en_jets_x - my_jets_x),
            my_cvn_hp,
            en_cvn_hp,
            self.tick / MAX_TICKS,
            0.0,
        ]
        return np.array(obs[: self.obs_dim], dtype=np.float32)

    def _apply_branch_commands(self, side: str, acts: np.ndarray):
        """acts = [naval_cmd, air_cmd, msl_cmd, sub_cmd, sam_cmd]."""
        naval_cmd, air_cmd, msl_cmd, sub_cmd, _ = [int(a) for a in acts]
        enemy = "EAST" if side == "WEST" else "WEST"
        direction = 1.0 if side == "WEST" else -1.0
        my_u = [u for u in self.units if u.side == side and u.alive]
        en_u = [u for u in self.units if u.side == enemy and u.alive]
        if not en_u:
            return

        dt_hr = DT_SEC / 3600.0
        center_x = 2000.0

        for u in my_u:
            if u.cooldown > 0:
                u.cooldown -= 1

            # --- 1. REAL-TIME BRANCH MOVEMENT ---
            move_x, move_y = 0.0, 0.0
            if u.utype in ("CVN", "DDG"):
                if naval_cmd == 1:      # PUSH_ZONE (DDGs push hard into central zone, CVN trails safely)
                    target_x = center_x - direction * (520.0 if u.utype == "CVN" else 80.0)
                    move_x = 1.0 if target_x > u.x + 25 else (-1.0 if target_x < u.x - 25 else 0.0)
                elif naval_cmd == 2:    # EVADE_BACK
                    move_x = -direction
                else:                   # HOLD_SCREEN
                    move_x = 0.0
            elif u.utype == "FIGHTER":
                if air_cmd == 0:        # CAP_DEFEND: orbit around friendly fleet / central zone edge
                    home_x = 1150.0 if side == "WEST" else 2850.0
                    move_x = 1.0 if home_x > u.x + 60 else (-1.0 if home_x < u.x - 60 else 0.0)
                elif air_cmd == 1:      # HUNT_JETS: intercept nearest enemy fighter
                    ejets = [e for e in en_u if e.utype == "FIGHTER"]
                    tgt = min(ejets, key=lambda e: math.hypot(e.x - u.x, e.y - u.y)) if ejets else en_u[0]
                    dx, dy = tgt.x - u.x, tgt.y - u.y
                    n = max(1e-6, math.hypot(dx, dy))
                    move_x, move_y = dx / n, dy / n
                else:                   # STRIKE_SURFACE: push toward enemy DDGs/SAMs/ASBMs
                    surf = [e for e in en_u if e.utype in ("DDG", "CVN", "ASBM", "SAM")]
                    tgt = min(surf, key=lambda e: math.hypot(e.x - u.x, e.y - u.y)) if surf else en_u[0]
                    dx, dy = tgt.x - u.x, tgt.y - u.y
                    n = max(1e-6, math.hypot(dx, dy))
                    move_x, move_y = dx / n, dy / n
            elif u.utype == "SUB":
                if sub_cmd == 1:        # AMBUSH_CVN
                    cvns = [e for e in en_u if e.utype == "CVN"]
                    tgt = cvns[0] if cvns else en_u[0]
                    dx, dy = tgt.x - u.x, tgt.y - u.y
                    n = max(1e-6, math.hypot(dx, dy))
                    move_x, move_y = dx / n, dy / n
                elif sub_cmd == 2:      # HUNT_DDGS
                    ddgs = [e for e in en_u if e.utype == "DDG"]
                    tgt = min(ddgs, key=lambda e: math.hypot(e.x - u.x, e.y - u.y)) if ddgs else en_u[0]
                    dx, dy = tgt.x - u.x, tgt.y - u.y
                    n = max(1e-6, math.hypot(dx, dy))
                    move_x, move_y = dx / n, dy / n
                else:                   # STEALTH_PATROL into center zone
                    move_x = 1.0 if center_x > u.x + 80 else (-1.0 if center_x < u.x - 80 else 0.0)
            elif u.utype in ("ASBM", "HIMARS_MLRS"):
                # Shoot-and-scoot lateral repositioning
                move_y = self.rng.choice([-0.6, 0.0, 0.6])

            if u.speed_kmh > 0 and (move_x != 0.0 or move_y != 0.0):
                step_km = u.speed_kmh * dt_hr * 10.0
                u.x = max(120.0, min(MAP_W - 120.0, u.x + move_x * step_km))
                u.y = max(120.0, min(MAP_H - 120.0, u.y + (move_y if move_y != 0 else self.rng.uniform(-0.25, 0.25)) * step_km))

            # --- 2. LOGICAL WEAPON & TARGET SELECTION ---
            if u.ammo <= 0 or u.weapon_range_km <= 0 or u.cooldown > 0:
                continue

            # Hold fire check for long-range missile units
            if u.utype in ("DDG", "ASBM", "HIMARS_MLRS") and msl_cmd == 0:
                continue

            valid_targets = []
            for e in en_u:
                d = math.hypot(e.x - u.x, e.y - u.y)
                detect_r = max(u.radar_range_km, u.weapon_range_km * 0.92) * (1.0 - e.stealth * 0.50)
                if d <= u.weapon_range_km and (d <= detect_r or u.utype in ("ASBM", "DDG", "SUB")):
                    valid_targets.append((d, e))
            if not valid_targets:
                continue

            if u.utype == "FIGHTER":
                if air_cmd == 1:  # HUNT_JETS -> BVR air-to-air dogfight!
                    valid_targets.sort(key=lambda t: (0 if t[1].utype == "FIGHTER" else 1, t[0]))
                elif air_cmd == 2:  # STRIKE_SURFACE -> hit DDGs / SAMs / ASBMs
                    valid_targets.sort(key=lambda t: (0 if t[1].utype in ("ASBM", "SAM", "DDG", "CVN") else 1, t[0]))
                else:  # CAP_DEFEND -> engage closest threat
                    valid_targets.sort(key=lambda t: (0 if t[1].utype == "FIGHTER" else 1, t[0]))
                salvo = min(u.ammo, 2)
            elif u.utype == "SUB":
                if sub_cmd == 1:
                    valid_targets.sort(key=lambda t: (0 if t[1].utype == "CVN" else 1, t[0]))
                else:
                    valid_targets.sort(key=lambda t: (0 if t[1].utype in ("DDG", "CVN") else 1, t[0]))
                salvo = min(u.ammo, 2)
            else:  # DDG / ASBM / HIMARS_MLRS
                if msl_cmd == 1:  # STRIKE_FLEET -> Carriers & Destroyers
                    valid_targets.sort(key=lambda t: (0 if t[1].utype in ("CVN", "DDG") else 1, t[0]))
                    salvo = min(u.ammo, 3 if u.utype in ("DDG", "ASBM") else 2)
                else:  # SEAD_SAMS -> Suppress Enemy Air Defense & Launchers
                    valid_targets.sort(key=lambda t: (0 if t[1].utype in ("SAM", "ASBM", "HIMARS_MLRS") else 1, t[0]))
                    salvo = min(u.ammo, 2)

            tgt = valid_targets[0][1]
            if u.utype == "ASBM":
                mtype, mspeed, pk = "ASBM", 9800.0, 0.56
                u.cooldown = 5
            elif u.utype == "FIGHTER":
                mtype, mspeed, pk = "AAM", 5200.0, 0.65 if tgt.utype == "FIGHTER" else 0.60
                u.cooldown = 4
            elif u.utype == "HIMARS_MLRS":
                mtype, mspeed, pk = "ROCKET", 3600.0, 0.56
                u.cooldown = 5
            else:
                mtype, mspeed, pk = "CRUISE", 1850.0 if u.country == "China" else 980.0, 0.60
                u.cooldown = 5

            for _ in range(salvo):
                u.ammo -= 1
                self.stats["missiles_fired"][side] += 1
                self.missiles.append(Missile(
                    side=side, country=u.country, mtype=mtype, x=u.x, y=u.y,
                    target_uid=tgt.uid, speed_kmh=mspeed, pk_base=pk,
                    trail=[(u.x, u.y)],
                ))

    def _step_missiles_and_defense(self, west_sam: int, east_sam: int):
        self.intercept_events.clear()
        self.hit_events.clear()
        dt_hr = DT_SEC / 3600.0

        for m in self.missiles:
            if not m.alive:
                continue
            tgt = self.unit_map.get(m.target_uid)
            if tgt is None or not tgt.alive:
                m.alive = False
                continue

            dx, dy = tgt.x - m.x, tgt.y - m.y
            d = math.hypot(dx, dy)
            step_km = m.speed_kmh * dt_hr * 10.0
            if d > 1e-6:
                move = min(d, step_km)
                m.x += (dx / d) * move
                m.y += (dy / d) * move
                m.trail.append((m.x, m.y))
                if len(m.trail) > 10:
                    m.trail.pop(0)

            defender_side = tgt.side
            sam_mode = west_sam if defender_side == "WEST" else east_sam
            # Logical SAM doctrine: SAVE_FOR_HVU only spends interceptors defending CVN/DDG/SAM/ASBM
            if sam_mode == 0 and tgt.utype not in ("CVN", "DDG", "SAM", "ASBM"):
                defenders = []
            else:
                defenders = [
                    u for u in self.units
                    if u.side == defender_side and u.alive and u.interceptors > 0 and u.intercept_range_km > 0
                    and math.hypot(u.x - m.x, u.y - m.y) <= u.intercept_range_km
                ]
            if defenders:
                defenders.sort(key=lambda u: math.hypot(u.x - m.x, u.y - m.y))
                d_unit = defenders[0]
                d_unit.interceptors -= 1
                p_int = (0.44 if m.mtype == "ASBM" else 0.62) + (0.08 if sam_mode == 1 else 0.0)
                if self.rng.random() < p_int:
                    m.alive = False
                    self.stats["missiles_intercepted"][defender_side] += 1
                    self.intercept_events.append((m.x, m.y, defender_side))
                    continue

            if math.hypot(tgt.x - m.x, tgt.y - m.y) <= 28.0:
                m.alive = False
                p_hit = m.pk_base * (1.0 - tgt.stealth * 0.25)
                if self.rng.random() < p_hit:
                    tgt.hits_taken += 1
                    self.stats["hits_landed"][m.side] += 1
                    self.hit_events.append((tgt.x, tgt.y, tgt.side))
                    if tgt.hits_taken >= tgt.hits_to_kill:
                        tgt.alive = False
                        if tgt.utype == "FIGHTER":
                            self.stats["jets_shot_down"][tgt.side] += 1

        self.missiles = [m for m in self.missiles if m.alive]

    def step(self, west_acts: np.ndarray, east_acts: np.ndarray):
        prev_w, prev_e = self._power_ratio("WEST"), self._power_ratio("EAST")
        prev_zw, prev_ze = self.zone_score["WEST"], self.zone_score["EAST"]

        self.tick += 1
        self._apply_branch_commands("WEST", west_acts)
        self._apply_branch_commands("EAST", east_acts)
        self._step_missiles_and_defense(int(west_acts[4]), int(east_acts[4]))

        # Central Strategic Zone Control (forces real combat — hiding in the corner loses!)
        zw_pres = self._zone_presence("WEST")
        ze_pres = self._zone_presence("EAST")
        if zw_pres > ze_pres + 1.5:
            self.zone_score["WEST"] = min(100.0, self.zone_score["WEST"] + 0.85)
        elif ze_pres > zw_pres + 1.5:
            self.zone_score["EAST"] = min(100.0, self.zone_score["EAST"] + 0.85)

        cur_w, cur_e = self._power_ratio("WEST"), self._power_ratio("EAST")

        # Dense multi-domain reward: attrition + central zone control
        r_w = (prev_e - cur_e) * 14.0 - (prev_w - cur_w) * 10.0 + (self.zone_score["WEST"] - prev_zw) * 0.12 - (self.zone_score["EAST"] - prev_ze) * 0.12
        r_e = (prev_w - cur_w) * 14.0 - (prev_e - cur_e) * 10.0 + (self.zone_score["EAST"] - prev_ze) * 0.12 - (self.zone_score["WEST"] - prev_zw) * 0.12

        done = False
        winner = "DRAW"
        if self.zone_score["WEST"] >= 100.0 or (cur_e <= 0.50 and cur_w > 0.50):
            done, winner = True, "WEST"
            r_w += 8.0; r_e -= 8.0
        elif self.zone_score["EAST"] >= 100.0 or (cur_w <= 0.50 and cur_e > 0.50):
            done, winner = True, "EAST"
            r_e += 8.0; r_w -= 8.0
        elif self.tick >= MAX_TICKS:
            done = True
            score_w = cur_w * 100.0 + self.zone_score["WEST"] * 0.35
            score_e = cur_e * 100.0 + self.zone_score["EAST"] * 0.35
            if score_w > score_e + 2.0:
                winner = "WEST"; r_w += 3.0; r_e -= 3.0
            elif score_e > score_w + 2.0:
                winner = "EAST"; r_e += 3.0; r_w -= 3.0

        info = {
            "tick": self.tick,
            "winner": winner,
            "west_country": self.west_name,
            "east_country": self.east_name,
            "west_power_pct": round(cur_w * 100.0, 1),
            "east_power_pct": round(cur_e * 100.0, 1),
            "west_zone": round(self.zone_score["WEST"], 1),
            "east_zone": round(self.zone_score["EAST"], 1),
            "west_alive": sum(1 for u in self.units if u.side == "WEST" and u.alive),
            "east_alive": sum(1 for u in self.units if u.side == "EAST" and u.alive),
            "stats": self.stats,
        }
        return self.get_obs("WEST"), self.get_obs("EAST"), r_w, r_e, done, info


def batched_ppo_update_cuda(
    model: MultiDomainTacticalNet,
    optimizer: torch.optim.Optimizer,
    scaler: torch.cuda.amp.GradScaler,
    obs_arr: np.ndarray,      # (T, N, 32)
    act_arr: np.ndarray,      # (T, N, 5)
    logp_arr: np.ndarray,     # (T, N)
    rew_arr: np.ndarray,      # (T, N)
    val_arr: np.ndarray,      # (T, N)
    done_arr: np.ndarray,     # (T, N)
    device: torch.device,
    gamma: float = 0.99,
    gae_lambda: float = 0.95,
    clip_eps: float = 0.2,
    epochs: int = 6,
    minibatch_size: int = 1024,
) -> float:
    """High-throughput GPU-accelerated GAE + Minibatch PPO update (lights up Tesla T4!)."""
    T, N = rew_arr.shape
    adv = np.zeros((T, N), dtype=np.float32)
    last_gae = np.zeros(N, dtype=np.float32)
    for t in reversed(range(T)):
        next_nonterm = 1.0 - done_arr[t]
        next_val = val_arr[t + 1] if t + 1 < T else np.zeros(N, dtype=np.float32)
        delta = rew_arr[t] + gamma * next_val * next_nonterm - val_arr[t]
        last_gae = delta + gamma * gae_lambda * next_nonterm * last_gae
        adv[t] = last_gae
    ret = adv + val_arr

    B = T * N
    obs_t = torch.as_tensor(obs_arr.reshape(B, -1), dtype=torch.float32, device=device)
    act_t = torch.as_tensor(act_arr.reshape(B, 5), dtype=torch.long, device=device)
    old_logp_t = torch.as_tensor(logp_arr.reshape(B), dtype=torch.float32, device=device)
    ret_t = torch.as_tensor(ret.reshape(B), dtype=torch.float32, device=device)
    adv_t = torch.as_tensor(adv.reshape(B), dtype=torch.float32, device=device)
    adv_t = (adv_t - adv_t.mean()) / (adv_t.std() + 1e-8)

    last_loss = 0.0
    for _ in range(epochs):
        perm = torch.randperm(B, device=device)
        for start in range(0, B, minibatch_size):
            mb = perm[start : start + minibatch_size]
            with torch.amp.autocast("cuda", enabled=(device.type == "cuda")):
                logits_list, vals = model(obs_t[mb])
                logp_new = torch.zeros(mb.shape[0], device=device)
                ent = torch.zeros(mb.shape[0], device=device)
                for h_i, lg in enumerate(logits_list):
                    dist = Categorical(logits=lg)
                    logp_new += dist.log_prob(act_t[mb, h_i])
                    ent += dist.entropy()
                ratio = torch.exp(logp_new - old_logp_t[mb])
                s1 = ratio * adv_t[mb]
                s2 = torch.clamp(ratio, 1.0 - clip_eps, 1.0 + clip_eps) * adv_t[mb]
                actor_loss = -torch.min(s1, s2).mean()
                critic_loss = 0.5 * ((ret_t[mb] - vals) ** 2).mean()
                loss = actor_loss + critic_loss - 0.015 * ent.mean()

            optimizer.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            nn.utils.clip_grad_norm_(model.parameters(), 0.5)
            scaler.step(optimizer)
            scaler.update()
            last_loss = float(loss.item())
    return last_loss
