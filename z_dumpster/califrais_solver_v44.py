import pandas as pd
import numpy as np
import math
import random
import time
import sys
import os
import itertools
import copy

# --- CONFIGURATION ---
OUTPUT_PREFIX = "solution_v44"
VEHICLES_FILE = 'vehicles.csv'

# KEY CHANGE: 10% Buffer. 
# We buy our way out of the "CapFail" problem with slightly bigger trucks.
CAPACITY_BUFFER = 1.10 

# TARGETS
TARGETS = [
    # INSTANCE 5: N=6 with 10% slack. Should solve instantly.
    (5, 6, 600),
    
    # INSTANCE 6: N=8.
    (6, 8, 900),

    # INSTANCE 7: N=12.
    (7, 12, 900),

    # INSTANCE 8: N=15.
    (8, 15, 900),

    # INSTANCE 9: N=20.
    (9, 20, 1200),
    
    # INSTANCE 10: N=27.
    (10, 27, 1200)
]

# --- CONSTANTS ---
RHO = 6.371e6
OMEGA = 2 * math.pi / 86400

# --- DATA CLASSES ---
class VehicleFamily:
    def __init__(self, row):
        self.id = int(row['family'])
        self.max_capacity = float(row['max_capacity'])
        self.rental_cost = float(row['rental_cost'])
        self.fuel_cost = float(row['fuel_cost'])
        self.radius_cost = float(row['radius_cost'])
        self.speed = float(row['speed'])
        self.parking_time = float(row['parking_time'])
        self.alpha = [float(row[f'fourier_cos_{i}']) for i in range(4)]
        self.beta = [float(row[f'fourier_sin_{i}']) for i in range(4)]

    def get_traffic_factor(self, t):
        term1 = OMEGA * t
        term2 = 2 * term1
        term3 = 3 * term1
        gamma = (self.alpha[0] +
                 self.alpha[1] * math.cos(term1) + self.beta[1] * math.sin(term1) +
                 self.alpha[2] * math.cos(term2) + self.beta[2] * math.sin(term2) +
                 self.alpha[3] * math.cos(term3) + self.beta[3] * math.sin(term3))
        return max(0.1, gamma)

class Order:
    def __init__(self, row, depot_lat):
        self.id = int(row['id'])
        self.lat = float(row['latitude'])
        self.lon = float(row['longitude'])
        self.weight = float(row['order_weight']) if pd.notna(row['order_weight']) else 0.0
        self.window_start = float(row['window_start']) if pd.notna(row['window_start']) else 0.0
        self.window_end = float(row['window_end']) if pd.notna(row['window_end']) else 86400.0 * 2
        self.duration = float(row['delivery_duration']) if pd.notna(row['delivery_duration']) else 0.0
        self.x = RHO * math.cos(math.radians(depot_lat)) * math.radians(self.lon)
        self.y = RHO * math.radians(self.lat)
        self.angle = math.atan2(self.y, self.x)

class Route:
    def __init__(self, family, depot):
        self.family = family
        self.orders = []
        self.total_weight = 0.0
        self.depot = depot
        self._cached_metrics = None 

    def calculate_metrics(self, penalty_mult=1.0):
        if self._cached_metrics is not None and self._cached_penalty == penalty_mult: 
            return self._cached_metrics
        
        # 1. Capacity
        cap_diff = max(0.0, self.total_weight - self.family.max_capacity)
        # Dynamic penalty scaling
        c_cap = cap_diff * (1000000.0 * penalty_mult)

        # 2. Time Window
        possible_starts = [0, 900, 1800, 2700, 3600, 5400] 
        best_delay = float('inf')
        
        dists = []
        curr = self.depot
        coords = []
        for o in self.orders:
            d = abs(curr.x - o.x) + abs(curr.y - o.y)
            dists.append(d)
            coords.append((o.x, o.y))
            curr = o
        dists.append(abs(curr.x - self.depot.x) + abs(curr.y - self.depot.y))
        total_dist_manhattan = sum(dists)
        
        for st in possible_starts:
            curr_t = st
            delay_sum = 0.0
            for i, order in enumerate(self.orders):
                dist = dists[i]
                ref = (dist / self.family.speed) + self.family.parking_time
                gamma = self.family.get_traffic_factor(curr_t)
                travel = ref * gamma
                arr = curr_t + travel
                
                if arr > order.window_end:
                    delay_sum += (arr - order.window_end)
                    start_s = arr
                else:
                    start_s = max(arr, order.window_start)
                curr_t = start_s + order.duration
            
            if delay_sum < best_delay: best_delay = delay_sum
            if best_delay == 0: break
            
        c_rent = self.family.rental_cost
        c_fuel = self.family.fuel_cost * total_dist_manhattan
        
        c_rad = 0.0
        if len(self.orders) > 1:
            max_d2 = 0.0
            for i in range(len(coords)):
                for j in range(i+1, len(coords)):
                    dx = coords[i][0]-coords[j][0]
                    dy = coords[i][1]-coords[j][1]
                    d2 = dx*dx + dy*dy
                    if d2 > max_d2: max_d2 = d2
            c_rad = self.family.radius_cost * (0.5 * math.sqrt(max_d2))
            
        base_cost = c_rent + c_fuel + c_rad
        self._cached_metrics = (base_cost, best_delay, c_cap)
        self._cached_penalty = penalty_mult
        return (base_cost, best_delay, c_cap)

    def invalidate_cache(self):
        self._cached_metrics = None
        self._cached_penalty = None

# --- LOADERS ---
def load_data(inst_id):
    fname = f"instance_{inst_id:02d}.csv"
    if not os.path.exists(fname): return None, None, None
    v = pd.read_csv(VEHICLES_FILE)
    fams = [VehicleFamily(r) for _, r in v.iterrows()]
    i_df = pd.read_csv(fname)
    d_row = i_df.iloc[0]
    d_lat = d_row['latitude']
    depot = Order(d_row, d_lat)
    depot.x = RHO * math.cos(math.radians(d_lat)) * math.radians(depot.lon)
    depot.y = RHO * math.radians(d_lat)
    orders = [Order(r, d_lat) for _, r in i_df.iloc[1:].iterrows()]
    return fams, orders, depot

def get_goldilocks_fleets(families, orders, n_target):
    total_weight = sum(o.weight for o in orders)
    candidates = []
    iterable = itertools.combinations_with_replacement(families, n_target)
    
    valid_mixes = []
    for mix_tuple in iterable:
        mix = list(mix_tuple)
        cap = sum(f.max_capacity for f in mix)
        
        # 10% BUFFER IS HERE
        if cap >= total_weight * CAPACITY_BUFFER:
            cost = sum(f.rental_cost for f in mix)
            avg_speed = sum(f.speed for f in mix) / n_target
            mix.sort(key=lambda f: f.max_capacity, reverse=True)
            valid_mixes.append((avg_speed, cost, cap, mix))
            
    valid_mixes.sort(key=lambda x: (-x[0], x[1]))
    
    seen = set()
    for spd, cst, cap, mix in valid_mixes:
        h = tuple(sorted([f.id for f in mix]))
        if h not in seen:
            candidates.append((mix, spd, cst))
            seen.add(h)
        if len(candidates) >= 3: break
    return candidates

# --- SOLVER UTILS ---
def get_score(sol, penalty_mult=1.0):
    c_base = 0.0
    c_delay = 0.0
    c_cap = 0.0
    for r in sol:
        if not r.orders: continue
        b, d, c = r.calculate_metrics(penalty_mult)
        c_base += b
        c_delay += d
        c_cap += c
    # Optimization Score: Base + Delay*50 + Cap
    return c_base + (c_delay * 50.0 * penalty_mult) + c_cap, c_base, c_delay, c_cap

def init_regret(fleet, orders, depot):
    routes = [Route(f, depot) for f in fleet]
    unassigned = sorted(orders, key=lambda x: x.weight, reverse=True)
    
    while unassigned:
        best_o = -1; max_regret = -1; best_ins = None
        for i, o in enumerate(unassigned):
            costs = []
            for r_idx, r in enumerate(routes):
                if r.total_weight + o.weight > r.family.max_capacity:
                    costs.append((1e9, r_idx, 0))
                    continue
                
                best_cost = float('inf'); best_p = 0
                if not r.orders:
                    best_cost = (abs(depot.x-o.x)+abs(depot.y-o.y)); best_p = 0
                else:
                    for p in range(len(r.orders)+1):
                        prev = r.orders[p-1] if p>0 else depot
                        curr = r.orders[p] if p<len(r.orders) else depot
                        add = (abs(prev.x-o.x)+abs(prev.y-o.y)) + (abs(o.x-curr.x)+abs(o.y-curr.y)) - (abs(prev.x-curr.x)+abs(prev.y-curr.y))
                        if add < best_cost: best_cost = add; best_p = p
                costs.append((best_cost, r_idx, best_p))
            
            costs.sort(key=lambda x: x[0])
            if not costs or costs[0][0] >= 1e9:
                best_ins = (0, 0, 0); max_regret = 1e10; best_o = i; break
            
            if len(costs) >= 2: regret = costs[1][0] - costs[0][0]
            else: regret = costs[0][0]
            
            if regret > max_regret: max_regret = regret; best_o = i; best_ins = costs[0]
            
        o = unassigned.pop(best_o)
        _, r_i, p_i = best_ins
        routes[r_i].orders.insert(p_i, o)
        routes[r_i].total_weight += o.weight
    return routes

def init_sweep(fleet, orders, depot):
    routes = [Route(f, depot) for f in fleet]
    sorted_orders = sorted(orders, key=lambda x: x.angle)
    r_idx = 0
    for o in sorted_orders:
        placed = False
        start_r = r_idx
        while not placed:
            r = routes[r_idx]
            if r.total_weight + o.weight <= r.family.max_capacity:
                r.orders.append(o)
                r.total_weight += o.weight
                placed = True
            else:
                r_idx = (r_idx + 1) % len(routes)
                if r_idx == start_r:
                    target = routes[random.randint(0, len(routes)-1)]
                    target.orders.append(o)
                    target.total_weight += o.weight
                    placed = True
    return routes

def apply_move(solution, op_type):
    active_idxs = [i for i, r in enumerate(solution) if r.orders]
    if not active_idxs: return False, None
    r1_idx = random.choice(active_idxs)
    r1 = solution[r1_idx]
    
    if op_type == '2opt':
        if len(r1.orders) < 3: return False, None
        i = random.randint(0, len(r1.orders)-2)
        j = random.randint(i+1, len(r1.orders))
        backup = list(r1.orders)
        r1.orders[i:j] = reversed(r1.orders[i:j])
        r1.invalidate_cache()
        return True, ('2opt', r1, backup)
    elif op_type == 'relocate':
        r2_idx = random.randint(0, len(solution)-1)
        r2 = solution[r2_idx]
        if not r1.orders: return False, None
        o_idx = random.randrange(len(r1.orders))
        o = r1.orders[o_idx]
        r1.orders.pop(o_idx); r1.total_weight -= o.weight; r1.invalidate_cache()
        ins_idx = random.randint(0, len(r2.orders))
        r2.orders.insert(ins_idx, o); r2.total_weight += o.weight; r2.invalidate_cache()
        return True, ('relocate', r1, r2, o_idx, ins_idx, o)
    elif op_type == 'swap':
        r2_idx = random.choice(active_idxs)
        r2 = solution[r2_idx]
        if not r1.orders or not r2.orders: return False, None
        i1 = random.randrange(len(r1.orders))
        i2 = random.randrange(len(r2.orders))
        o1, o2 = r1.orders[i1], r2.orders[i2]
        r1.orders[i1] = o2; r1.total_weight += (o2.weight - o1.weight)
        r2.orders[i2] = o1; r2.total_weight += (o2.weight - o1.weight)
        r1.invalidate_cache(); r2.invalidate_cache()
        return True, ('swap', r1, r2, i1, i2, o1, o2)
    return False, None

def revert_move(info):
    op = info[0]
    if op == '2opt':
        r1, backup = info[1], info[2]
        r1.orders = backup; r1.invalidate_cache()
    elif op == 'relocate':
        r1, r2, si, di, o = info[1:]
        r2.orders.pop(di); r2.total_weight -= o.weight; r2.invalidate_cache()
        r1.orders.insert(si, o); r1.total_weight += o.weight; r1.invalidate_cache()
    elif op == 'swap':
        r1, r2, i1, i2, o1, o2 = info[1:]
        r1.orders[i1] = o1; r1.total_weight += (o1.weight - o2.weight)
        r2.orders[i2] = o2; r2.total_weight += (o2.weight - o1.weight)
        r1.invalidate_cache(); r2.invalidate_cache()

def destroy_repair(sol, depot):
    active = [r for r in sol if r.orders]
    if not active: return
    all_o = []
    for r in active:
        for o in r.orders: all_o.append((r,o))
    n_rem = int(len(all_o) * 0.30)
    if n_rem < 2: return
    removed = []
    targets = random.sample(all_o, n_rem)
    for r, o in targets:
        r.orders.remove(o); r.total_weight -= o.weight; r.invalidate_cache()
        removed.append(o)
    random.shuffle(removed)
    for o in removed:
        best_cost = float('inf'); best_r = -1; best_p = -1
        for r_idx, r in enumerate(sol):
            pos_cands = [len(r.orders)]
            if len(r.orders)>0:
                pos_cands.extend(random.sample(range(len(r.orders)), min(3, len(r.orders))))
                pos_cands.append(0)
            for p in set(pos_cands):
                prev = r.orders[p-1] if p>0 else depot
                curr = r.orders[p] if p<len(r.orders) else depot
                cost = (abs(prev.x-o.x)+abs(prev.y-o.y)) + (abs(o.x-curr.x)+abs(o.y-curr.y)) - (abs(prev.x-curr.x)+abs(prev.y-curr.y))
                if r.total_weight + o.weight > r.family.max_capacity: cost += 1e7
                if cost < best_cost: best_cost = cost; best_r = r_idx; best_p = p
        if best_r != -1:
            sol[best_r].orders.insert(best_p, o); sol[best_r].total_weight += o.weight; sol[best_r].invalidate_cache()

def save_sol(sol, fname):
    active = [r for r in sol if r.orders]
    maxlen = max(len(r.orders) for r in active) if active else 0
    head = ['family'] + [f'order_{i+1}' for i in range(maxlen)]
    with open(fname, 'w') as f:
        f.write(','.join(head)+'\n')
        for r in active:
            line = [str(r.family.id)] + [str(o.id) for o in r.orders] + ['']*(maxlen-len(r.orders))
            f.write(','.join(line)+'\n')

def main():
    print("=== CALIFRAIS v44 (The Hammer) ===")
    
    summary = []

    for inst_id, target_n, duration in TARGETS:
        print(f"\n>>> TARGET: Instance {inst_id} | Force N={target_n} | Time={duration}s")
        
        fams, orders, depot = load_data(inst_id)
        if not fams: continue
        
        fleets = get_goldilocks_fleets(fams, orders, target_n)
        best_g_cost = float('inf')
        start_time = time.time()
        
        for f_idx, (fleet, speed, rent) in enumerate(fleets):
            if time.time() - start_time > duration: break
            
            fleet_time_share = (duration - (time.time() - start_time)) / (len(fleets) - f_idx)
            print(f"   Fleet {f_idx+1}/{len(fleets)}: {[f.id for f in fleet]} | Rent: {rent:.0f} | Spd: {speed:.1f}")
            
            fleet_start = time.time()
            restart_count = 0
            
            while time.time() < fleet_start + fleet_time_share:
                restart_count += 1
                
                # Hybrid Init
                if restart_count % 2 == 1:
                    curr_sol = init_regret(fleet, orders, depot)
                else:
                    curr_sol = init_sweep(fleet, orders, depot)
                    
                # Dynamic Penalty Handling
                pen_mult = 1.0
                curr_s, c_b, c_d, c_c = get_score(curr_sol, pen_mult)
                
                if c_d == 0 and c_c == 0:
                     if c_b < best_g_cost:
                        best_g_cost = c_b
                        save_sol(curr_sol, f"{OUTPUT_PREFIX}_{inst_id:02d}.csv")
                        print(f"      [R{restart_count} INIT] VALID: {c_b:.2f}")

                restart_limit = time.time() + 45
                best_local_clean = float('inf')
                temp = curr_s * 0.05
                it = 0
                overtime = False
                
                while time.time() < restart_limit and time.time() < fleet_start + fleet_time_share:
                    it += 1
                    
                    if not overtime and time.time() > restart_limit - 1:
                        if c_d > 0 and c_d < 300 and c_c == 0:
                            print(f"      [R{restart_count}] OVERTIME! (Delay {c_d:.0f})")
                            restart_limit += 60
                            pen_mult *= 2.0
                            overtime = True
                    
                    # RAMP UP PENALTY IF STUCK
                    if it % 200 == 0:
                        if c_d > 0 or c_c > 0: pen_mult *= 1.5
                        else: pen_mult = max(1.0, pen_mult * 0.9)
                        curr_s, _, _, _ = get_score(curr_sol, pen_mult)
                    
                    is_polished = (c_d == 0 and c_c == 0)
                    if is_polished and random.random() < 0.9: 
                        op = random.choice(['relocate', 'swap', '2opt'])
                        is_lns = False
                    else:
                        is_lns = (random.random() < 0.05)
                        
                    backup = None
                    if is_lns:
                        backup = [copy.deepcopy(r) for r in curr_sol]
                        destroy_repair(curr_sol, depot)
                        suc = True
                    else:
                        op = random.choice(['relocate', 'swap', '2opt'])
                        suc, info = apply_move(curr_sol, op)
                    
                    if not suc: continue
                    
                    new_s, n_b, n_d, n_c = get_score(curr_sol, pen_mult)
                    delta = new_s - curr_s
                    
                    if delta < 0 or random.random() < math.exp(-delta / max(temp, 1e-5)):
                        curr_s = new_s
                        c_d, c_c = n_d, n_c
                        if n_d == 0 and n_c == 0:
                            if n_b < best_local_clean:
                                best_local_clean = n_b
                                print(f"      [R{restart_count} I{it}] VALID: {n_b:.2f}")
                                if n_b < best_g_cost:
                                    best_g_cost = n_b
                                    save_sol(curr_sol, f"{OUTPUT_PREFIX}_{inst_id:02d}.csv")
                                    if not overtime: restart_limit += 30
                    else:
                        if is_lns: curr_sol = backup
                        else: revert_move(info)
                    temp *= 0.9995
                
                if best_local_clean == float('inf') and c_d < 5000:
                     msg = f"Delay {c_d:.0f}"
                     if c_c > 0: msg += f" CapFail"
                     print(f"      [R{restart_count}] Close. {msg}")

        status = f"Best: {best_g_cost:.2f}" if best_g_cost != float('inf') else "FAILED"
        summary.append((inst_id, target_n, status))

    print("\n=== FINAL REPORT ===")
    for i, n, s in summary:
        print(f"Instance {i} | N={n} | {s}")

if __name__ == "__main__":
    main()