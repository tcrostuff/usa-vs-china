#!/usr/bin/env python3
"""
Real-Time Data-Driven Conventional Wargame Engine (USA vs. China, 2026 Data)
- Zero nukes (conventional weapons only)
- Supports 100% BLIND isolated training:
    * T4 #1 loads ONLY usa_military_data_2026.json (self-play / mirror sparring)
    * T4 #2 loads ONLY china_military_data_2026.json (self-play / mirror sparring)
    * Final Battle loads BOTH JSONs + both blind-trained PPO checkpoints head-to-head
- Both AI commanders (PyTorch PPO Actor-Critic networks) act simultaneously in real time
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

# Theater geometry: 4000 km (x) x 2400 km (y), 1 tick = 15 simulated seconds
MAP_W = 4000.0
MAP_H = 2400.0
DT_SEC = 15.0
MAX_TICKS = 360  # 90 minutes of high-intensity real-time conventional combat


@dataclass
class Unit:
    uid: str
    side: str          # "WEST" or "EAST"
    country: str       # "United States" or "China"
    utype: str         # "CVN", "DDG", "SUB", "FIGHTER", "ASBM", "SAM", "HIMARS_MLRS"
    x: float
    y: float
    speed_kmh: float
    weapon_range_km: float
    intercept_range_km: float
    radar_range_km: float
    stealth: float     # 0.0 (normal) to 0.65 (5th-gen stealth / quiet sub)
    ammo: int
    max_ammo: int
    interceptors: int
    max_interceptors: int
    hits_to_kill: int
    hits_taken: int = 0
    cooldown: int = 0
    alive: bool = True
    weight: float = 1.0  # Combat-power weight for objective 50% attrition threshold


@dataclass
class Missile:
    side: str
    country: str
    mtype: str         # "CRUISE", "ASBM", "AAM", "ROCKET"
    x: float
    y: float
    target_uid: str
    speed_kmh: float
    pk_base: float     # Base hit probability if not intercepted
    alive: bool = True
    trail: List[Tuple[float, float]] = field(default_factory=list)


class PPOActorCritic(nn.Module):
    """Identical Actor-Critic neural network architecture used on BOTH Colab T4 GPUs."""

    def __init__(self, obs_dim: int = 24, act_dim: int = 6, hidden: int = 128):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(obs_dim, hidden),
            nn.Tanh(),
            nn.Linear(hidden, hidden),
            nn.Tanh(),
        )
        self.actor = nn.Linear(hidden, act_dim)
        self.critic = nn.Linear(hidden, 1)

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        h = self.net(x)
        return self.actor(h), self.critic(h)

    def act(self, obs_np: np.ndarray, device: torch.device, deterministic: bool = False):
        obs_t = torch.as_tensor(obs_np, dtype=torch.float32, device=device).unsqueeze(0)
        with torch.no_grad():
            logits, val = self.forward(obs_t)
            dist = Categorical(logits=logits)
            action = torch.argmax(logits, dim=-1) if deterministic else dist.sample()
            logp = dist.log_prob(action)
        return int(action.item()), float(logp.item()), float(val.item())


class RealTimeWargameEnv:
    """
    Real-time simultaneous conventional combat environment.
    - Pass ONLY `west_json_path` (with `east_json_path=None`) for 100% blind self-play
      training on a single country's data (zero knowledge of the other country).
    - Pass BOTH `west_json_path` and `east_json_path` for the live USA vs. China battle.

    Discrete tactical command space (6 real-time commander actions per tick):
      0 = ADVANCE_ENGAGE     (push naval/air forward, fire at nearest target in range)
      1 = MASS_SALVO         (coordinated salvo at enemy carriers/destroyers to saturate air defense)
      2 = AIR_SUPERIORITY    (commit stealth fighters forward to hunt enemy jets & launchers)
      3 = DEFENSIVE_STANDOFF (pull high-value ships back, conserve ammo, prioritize SAM/Aegis intercept)
      4 = FLANK_STRIKE       (push subs & long-range rocket/missile batteries against ships/SAMs)
      5 = HOLD_COUNTERFIRE   (hold formation, counter-fire only at detected active threats)
    """

    ACTION_NAMES = [
        "ADVANCE_ENGAGE",
        "MASS_SALVO",
        "AIR_SUPERIORITY",
        "DEFENSIVE_STANDOFF",
        "FLANK_STRIKE",
        "HOLD_COUNTERFIRE",
    ]

    def __init__(
        self,
        west_json_path: str,
        east_json_path: Optional[str] = None,
        seed: Optional[int] = None,
    ):
        self.west_data = json.load(open(west_json_path, encoding="utf-8"))
        # Blind self-play mode: mirror the same country JSON if no opponent JSON is provided
        self.east_data = (
            json.load(open(east_json_path, encoding="utf-8"))
            if east_json_path is not None
            else self.west_data
        )
        self.west_name = self.west_data["country"]
        self.east_name = self.east_data["country"]
        self.rng = random.Random(seed)
        self.obs_dim = 24
        self.act_dim = 6
        self.reset(seed=seed)

    def _spawn_country_force(self, data: dict, side: str) -> List[Unit]:
        """Builds a country's proportional 1:10 theater task force strictly from its JSON."""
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
                    x=sx(650.0), y=800.0 + i * 800.0,
                    speed_kmh=float(u["top_speed_kmh"]),
                    weapon_range_km=0.0, intercept_range_km=50.0, radar_range_km=450.0,
                    stealth=0.0, ammo=0, max_ammo=0, interceptors=58, max_interceptors=58,
                    hits_to_kill=6, weight=6.0,
                ))
            for i in range(8):
                u = u_map["us_ddg"]
                units.append(Unit(
                    uid=f"{tag}_DDG_{i}", side=side, country=country, utype="DDG",
                    x=sx(950.0 + (i % 2) * 140.0), y=320.0 + i * 250.0,
                    speed_kmh=float(u["top_speed_kmh"]),
                    weapon_range_km=2500.0, intercept_range_km=460.0, radar_range_km=450.0,
                    stealth=0.10, ammo=40, max_ammo=40, interceptors=56, max_interceptors=56,
                    hits_to_kill=3, weight=3.0,
                ))
            for i in range(6):
                u = u_map["us_ssn"]
                units.append(Unit(
                    uid=f"{tag}_SUB_{i}", side=side, country=country, utype="SUB",
                    x=sx(1250.0), y=380.0 + i * 320.0,
                    speed_kmh=float(u["top_speed_kmh"]),
                    weapon_range_km=2500.0, intercept_range_km=0.0, radar_range_km=220.0,
                    stealth=0.65, ammo=12, max_ammo=12, interceptors=0, max_interceptors=0,
                    hits_to_kill=2, weight=2.5,
                ))
            for i in range(18):
                units.append(Unit(
                    uid=f"{tag}_JET_{i}", side=side, country=country, utype="FIGHTER",
                    x=sx(800.0 + (i % 3) * 110.0), y=260.0 + i * 108.0,
                    speed_kmh=1960.0, weapon_range_km=370.0,
                    intercept_range_km=160.0, radar_range_km=280.0,
                    stealth=0.55, ammo=6, max_ammo=6, interceptors=2, max_interceptors=2,
                    hits_to_kill=1, weight=1.5,
                ))
            for i in range(4):
                units.append(Unit(
                    uid=f"{tag}_SAM_{i}", side=side, country=country, utype="SAM",
                    x=sx(420.0), y=500.0 + i * 460.0,
                    speed_kmh=0.0, weapon_range_km=0.0, intercept_range_km=160.0, radar_range_km=320.0,
                    stealth=0.0, ammo=0, max_ammo=0, interceptors=16, max_interceptors=16,
                    hits_to_kill=1, weight=1.5,
                ))
            for i in range(4):
                units.append(Unit(
                    uid=f"{tag}_HIMARS_{i}", side=side, country=country, utype="HIMARS_MLRS",
                    x=sx(520.0), y=620.0 + i * 390.0,
                    speed_kmh=94.0, weapon_range_km=500.0, intercept_range_km=0.0, radar_range_km=180.0,
                    stealth=0.15, ammo=6, max_ammo=6, interceptors=0, max_interceptors=0,
                    hits_to_kill=1, weight=1.2,
                ))
        else:
            units.append(Unit(
                uid=f"{tag}_CV_0", side=side, country=country, utype="CVN",
                x=sx(650.0), y=1200.0,
                speed_kmh=56.0, weapon_range_km=0.0, intercept_range_km=40.0, radar_range_km=420.0,
                stealth=0.0, ammo=0, max_ammo=0, interceptors=40, max_interceptors=40,
                hits_to_kill=5, weight=5.5,
            ))
            for i in range(5):
                units.append(Unit(
                    uid=f"{tag}_DDG_{i}", side=side, country=country, utype="DDG",
                    x=sx(950.0 + (i % 2) * 140.0), y=420.0 + i * 390.0,
                    speed_kmh=56.0, weapon_range_km=540.0,
                    intercept_range_km=260.0, radar_range_km=450.0,
                    stealth=0.12, ammo=48, max_ammo=48, interceptors=64, max_interceptors=64,
                    hits_to_kill=3, weight=3.2,
                ))
            for i in range(6):
                units.append(Unit(
                    uid=f"{tag}_SUB_{i}", side=side, country=country, utype="SUB",
                    x=sx(1250.0), y=380.0 + i * 320.0,
                    speed_kmh=46.0, weapon_range_km=540.0,
                    intercept_range_km=0.0, radar_range_km=210.0,
                    stealth=0.60, ammo=12, max_ammo=12, interceptors=0, max_interceptors=0,
                    hits_to_kill=2, weight=2.3,
                ))
            for i in range(14):
                units.append(Unit(
                    uid=f"{tag}_JET_{i}", side=side, country=country, utype="FIGHTER",
                    x=sx(800.0 + (i % 3) * 110.0), y=300.0 + i * 135.0,
                    speed_kmh=2130.0, weapon_range_km=200.0,
                    intercept_range_km=200.0, radar_range_km=290.0,
                    stealth=0.50, ammo=6, max_ammo=6, interceptors=2, max_interceptors=2,
                    hits_to_kill=1, weight=1.5,
                ))
            for i in range(6):
                units.append(Unit(
                    uid=f"{tag}_ASBM_{i}", side=side, country=country, utype="ASBM",
                    x=sx(420.0), y=360.0 + i * 330.0,
                    speed_kmh=65.0, weapon_range_km=4000.0,
                    intercept_range_km=0.0, radar_range_km=260.0,
                    stealth=0.20, ammo=8, max_ammo=8, interceptors=0, max_interceptors=0,
                    hits_to_kill=1, weight=2.8,
                ))
            for i in range(6):
                units.append(Unit(
                    uid=f"{tag}_SAM_{i}", side=side, country=country, utype="SAM",
                    x=sx(480.0), y=300.0 + i * 360.0,
                    speed_kmh=0.0, weapon_range_km=0.0, intercept_range_km=260.0,
                    radar_range_km=360.0, stealth=0.0, ammo=0, max_ammo=0,
                    interceptors=16, max_interceptors=16, hits_to_kill=1, weight=1.5,
                ))
            for i in range(6):
                units.append(Unit(
                    uid=f"{tag}_MLRS_{i}", side=side, country=country, utype="HIMARS_MLRS",
                    x=sx(560.0), y=420.0 + i * 310.0,
                    speed_kmh=76.0, weapon_range_km=500.0,
                    intercept_range_km=0.0, radar_range_km=180.0,
                    stealth=0.10, ammo=8, max_ammo=8, interceptors=0, max_interceptors=0,
                    hits_to_kill=1, weight=1.3,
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
        self.init_power = {
            "WEST": sum(u.weight for u in self.units if u.side == "WEST"),
            "EAST": sum(u.weight for u in self.units if u.side == "EAST"),
        }
        self.stats = {
            "missiles_fired": {"WEST": 0, "EAST": 0},
            "missiles_intercepted": {"WEST": 0, "EAST": 0},
            "hits_landed": {"WEST": 0, "EAST": 0},
        }
        return self.get_obs("WEST"), self.get_obs("EAST")

    def _power_ratio(self, side: str) -> float:
        cur = sum(u.weight for u in self.units if u.side == side and u.alive)
        return cur / max(1e-6, self.init_power[side])

    def _dist(self, a, b) -> float:
        return math.hypot(a.x - b.x, a.y - b.y)

    def get_obs(self, side: str) -> np.ndarray:
        """Side-agnostic normalized radar state (so a blind-trained model works on either side)."""
        enemy = "EAST" if side == "WEST" else "WEST"
        my_u = [u for u in self.units if u.side == side and u.alive]
        en_u = [u for u in self.units if u.side == enemy and u.alive]
        types = ["CVN", "DDG", "SUB", "FIGHTER", "ASBM", "SAM", "HIMARS_MLRS"]
        my_counts = [sum(1 for u in my_u if u.utype == t) / 20.0 for t in types]
        en_counts = [sum(1 for u in en_u if u.utype == t) / 20.0 for t in types]
        my_ammo = sum(u.ammo for u in my_u) / max(1, sum(u.max_ammo for u in self.units if u.side == side))
        my_int = sum(u.interceptors for u in my_u) / max(1, sum(u.max_interceptors for u in self.units if u.side == side))
        en_ammo = sum(u.ammo for u in en_u) / max(1, sum(u.max_ammo for u in self.units if u.side == enemy))
        inc_m = sum(1 for m in self.missiles if m.alive and m.side == enemy) / 30.0
        out_m = sum(1 for m in self.missiles if m.alive and m.side == side) / 30.0
        my_x = (np.mean([u.x for u in my_u]) / MAP_W) if my_u else 0.0
        en_x = (np.mean([u.x for u in en_u]) / MAP_W) if en_u else 0.0
        obs = my_counts + en_counts + [
            self._power_ratio(side),
            self._power_ratio(enemy),
            my_ammo,
            my_int,
            en_ammo,
            min(1.0, inc_m),
            min(1.0, out_m),
            abs(en_x - my_x),
            self.tick / MAX_TICKS,
            0.0,
        ]
        return np.array(obs[: self.obs_dim], dtype=np.float32)

    def _apply_commander_action(self, side: str, action: int):
        enemy = "EAST" if side == "WEST" else "WEST"
        direction = 1.0 if side == "WEST" else -1.0
        my_u = [u for u in self.units if u.side == side and u.alive]
        en_u = [u for u in self.units if u.side == enemy and u.alive]
        if not en_u:
            return

        dt_hr = DT_SEC / 3600.0
        for u in my_u:
            if u.cooldown > 0:
                u.cooldown -= 1

            move_dir = 0.0
            if action == 0:
                move_dir = direction * (1.0 if u.utype in ("DDG", "FIGHTER", "SUB", "CVN") else 0.3)
            elif action == 1:
                move_dir = direction * (0.2 if u.utype in ("DDG", "ASBM", "SUB") else 0.5)
            elif action == 2:
                move_dir = direction * (1.0 if u.utype == "FIGHTER" else -0.2)
            elif action == 3:
                move_dir = -direction * (1.0 if u.utype in ("CVN", "DDG") else 0.4)
            elif action == 4:
                move_dir = direction * (1.0 if u.utype in ("SUB", "HIMARS_MLRS", "ASBM") else 0.0)
            elif action == 5:
                move_dir = 0.0

            if u.speed_kmh > 0 and move_dir != 0.0:
                step_km = u.speed_kmh * dt_hr * 8.0
                u.x = max(120.0, min(MAP_W - 120.0, u.x + move_dir * step_km))
                u.y = max(120.0, min(MAP_H - 120.0, u.y + self.rng.uniform(-0.35, 0.35) * step_km))

            if u.ammo <= 0 or u.weapon_range_km <= 0 or u.cooldown > 0:
                continue

            valid_targets = []
            for e in en_u:
                d = self._dist(u, e)
                detect_limit = max(u.radar_range_km, u.weapon_range_km * 0.9) * (1.0 - e.stealth * 0.55)
                if d <= u.weapon_range_km and (d <= detect_limit or u.utype in ("ASBM", "DDG", "SUB")):
                    valid_targets.append((d, e))
            if not valid_targets:
                continue

            if action == 1:
                valid_targets.sort(key=lambda t: (0 if t[1].utype in ("CVN", "DDG") else 1, t[0]))
                salvo = min(u.ammo, 3 if u.utype in ("DDG", "ASBM") else 2)
            elif action == 2:
                valid_targets.sort(key=lambda t: (0 if t[1].utype in ("FIGHTER", "SAM", "ASBM") else 1, t[0]))
                salvo = min(u.ammo, 2 if u.utype == "FIGHTER" else 1)
            elif action == 3:
                if self.rng.random() > 0.35:
                    continue
                valid_targets.sort(key=lambda t: t[0])
                salvo = 1
            elif action == 4:
                valid_targets.sort(key=lambda t: (0 if t[1].utype in ("ASBM", "SAM", "CVN") else 1, t[0]))
                salvo = min(u.ammo, 2)
            else:
                valid_targets.sort(key=lambda t: t[0])
                salvo = min(u.ammo, 2 if action == 0 else 1)

            tgt = valid_targets[0][1]
            if u.utype == "ASBM":
                mtype, mspeed, pk = "ASBM", 9800.0, 0.52
                u.cooldown = 6
            elif u.utype == "FIGHTER":
                mtype, mspeed, pk = "AAM", 4900.0, 0.62 if tgt.utype == "FIGHTER" else 0.58
                u.cooldown = 4
            elif u.utype == "HIMARS_MLRS":
                mtype, mspeed, pk = "ROCKET", 3600.0, 0.55
                u.cooldown = 5
            else:
                mtype, mspeed, pk = "CRUISE", 1800.0 if u.country == "China" else 950.0, 0.60
                u.cooldown = 5

            for _ in range(salvo):
                u.ammo -= 1
                self.stats["missiles_fired"][side] += 1
                self.missiles.append(Missile(
                    side=side, country=u.country, mtype=mtype, x=u.x, y=u.y,
                    target_uid=tgt.uid, speed_kmh=mspeed, pk_base=pk,
                    trail=[(u.x, u.y)],
                ))

    def _step_missiles_and_defense(self, west_act: int, east_act: int):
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
            step_km = m.speed_kmh * dt_hr * 8.0
            if d > 1e-6:
                move = min(d, step_km)
                m.x += (dx / d) * move
                m.y += (dy / d) * move
                m.trail.append((m.x, m.y))
                if len(m.trail) > 12:
                    m.trail.pop(0)

            defender_side = tgt.side
            def_bonus = 0.12 if (west_act == 3 if defender_side == "WEST" else east_act == 3) else 0.0
            defenders = [
                u for u in self.units
                if u.side == defender_side and u.alive and u.interceptors > 0 and u.intercept_range_km > 0
                and math.hypot(u.x - m.x, u.y - m.y) <= u.intercept_range_km
            ]
            if defenders:
                defenders.sort(key=lambda u: math.hypot(u.x - m.x, u.y - m.y))
                d_unit = defenders[0]
                d_unit.interceptors -= 1
                p_int = (0.42 if m.mtype == "ASBM" else 0.64) + def_bonus
                if self.rng.random() < p_int:
                    m.alive = False
                    self.stats["missiles_intercepted"][defender_side] += 1
                    self.intercept_events.append((m.x, m.y, defender_side))
                    continue

            if math.hypot(tgt.x - m.x, tgt.y - m.y) <= 25.0:
                m.alive = False
                p_hit = m.pk_base * (1.0 - tgt.stealth * 0.25)
                if self.rng.random() < p_hit:
                    tgt.hits_taken += 1
                    self.stats["hits_landed"][m.side] += 1
                    self.hit_events.append((tgt.x, tgt.y, tgt.side))
                    if tgt.hits_taken >= tgt.hits_to_kill:
                        tgt.alive = False

        self.missiles = [m for m in self.missiles if m.alive]

    def step(self, west_action: int, east_action: int):
        prev_w = self._power_ratio("WEST")
        prev_e = self._power_ratio("EAST")

        self.tick += 1
        self._apply_commander_action("WEST", west_action)
        self._apply_commander_action("EAST", east_action)
        self._step_missiles_and_defense(west_action, east_action)

        cur_w = self._power_ratio("WEST")
        cur_e = self._power_ratio("EAST")

        r_w = (prev_e - cur_e) * 10.0 - (prev_w - cur_w) * 8.0
        r_e = (prev_w - cur_w) * 10.0 - (prev_e - cur_e) * 8.0

        done = False
        winner = "DRAW"
        if cur_e <= 0.50 and cur_w > 0.50:
            done, winner = True, "WEST"
            r_w += 5.0; r_e -= 5.0
        elif cur_w <= 0.50 and cur_e > 0.50:
            done, winner = True, "EAST"
            r_e += 5.0; r_w -= 5.0
        elif cur_w <= 0.50 and cur_e <= 0.50:
            done = True
            winner = "WEST" if cur_w > cur_e else ("EAST" if cur_e > cur_w else "DRAW")
        elif self.tick >= MAX_TICKS:
            done = True
            if cur_w > cur_e + 0.03:
                winner = "WEST"; r_w += 2.0; r_e -= 2.0
            elif cur_e > cur_w + 0.03:
                winner = "EAST"; r_e += 2.0; r_w -= 2.0

        info = {
            "tick": self.tick,
            "winner": winner,
            "west_country": self.west_name,
            "east_country": self.east_name,
            "west_power_pct": round(cur_w * 100.0, 1),
            "east_power_pct": round(cur_e * 100.0, 1),
            "west_alive": sum(1 for u in self.units if u.side == "WEST" and u.alive),
            "east_alive": sum(1 for u in self.units if u.side == "EAST" and u.alive),
            "stats": self.stats,
        }
        return self.get_obs("WEST"), self.get_obs("EAST"), r_w, r_e, done, info


def ppo_update(
    model: PPOActorCritic,
    optimizer: torch.optim.Optimizer,
    buf_obs: List[np.ndarray],
    buf_act: List[int],
    buf_logp: List[float],
    buf_rew: List[float],
    buf_val: List[float],
    device: torch.device,
    gamma: float = 0.99,
    clip_eps: float = 0.2,
    epochs: int = 4,
) -> float:
    """Standard PyTorch PPO clipped surrogate update on T4 GPU."""
    returns = []
    g = 0.0
    for r in reversed(buf_rew):
        g = r + gamma * g
        returns.insert(0, g)

    obs_t = torch.as_tensor(np.array(buf_obs), dtype=torch.float32, device=device)
    act_t = torch.as_tensor(buf_act, dtype=torch.long, device=device)
    old_logp_t = torch.as_tensor(buf_logp, dtype=torch.float32, device=device)
    ret_t = torch.as_tensor(returns, dtype=torch.float32, device=device)
    val_t = torch.as_tensor(buf_val, dtype=torch.float32, device=device)
    adv_t = ret_t - val_t
    if len(adv_t) > 1:
        adv_t = (adv_t - adv_t.mean()) / (adv_t.std() + 1e-8)

    last_loss = 0.0
    for _ in range(epochs):
        logits, vals = model(obs_t)
        dist = Categorical(logits=logits)
        logp = dist.log_prob(act_t)
        ratio = torch.exp(logp - old_logp_t)
        surr1 = ratio * adv_t
        surr2 = torch.clamp(ratio, 1.0 - clip_eps, 1.0 + clip_eps) * adv_t
        actor_loss = -torch.min(surr1, surr2).mean()
        critic_loss = 0.5 * ((ret_t - vals.squeeze(-1)) ** 2).mean()
        entropy = dist.entropy().mean()
        loss = actor_loss + critic_loss - 0.01 * entropy
        optimizer.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), 0.5)
        optimizer.step()
        last_loss = float(loss.item())
    return last_loss
