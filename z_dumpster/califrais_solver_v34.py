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
OUTPUT_PREFIX = "solution_v34"
VEHICLES_FILE = 'vehicles.csv'

# TARGETS (Instance, Target_N, Duration)
# We focus on the gaps identified in your v31 results.
TARGETS = [
    # Instance 5: Gap is small (~120). Likely N=7 with better trucks/routing.
    # We try N=7 optimized first, then N=6.
    (5, 7, 300), 
    (5, 6, 600),
    
    # Instance 6: Gap ~150. Likely N=8.
    (6, 8, 600),

    # Instance 7: Gap ~450. Likely N=12.
    (7, 12, 600),

    # Instance 8: Gap ~800. Likely N=15.
    (8, 15, 900),

    # Instance 9: Gap ~1900. Massive. Likely N=19 or 20.
    (9, 20, 1200),
    
    # Instance 10: Gap ~2200. Massive. Likely N=27.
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

class Route:
    def __init__(self, family, depot):
        self.family = family
        self.orders = []
        self.total_weight = 0.0
        self.depot = depot
        self._cached_metrics = None 

    def calculate_metrics(self):
        if self._cached_metrics is not None: return self._cached_metrics
        
        # 1. Capacity Check (Hard constraint for final validity, soft for search)
        cap_diff = max(0.0, self.total_weight - self.family.max_capacity)
        # Heavy penalty
        c_cap = cap_diff * 1000.0 

        # 2. Time Window / Delay
        possible_starts = [0, 900, 1800, 2700, 3600, 5400] 
        best_delay = float('inf')
        
        # Precompute geometry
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
                # Travel
                ref = (dist / self.family.speed) + self.family.parking_time
                gamma = self.family.get_traffic_factor(curr_t)
                travel = ref * gamma
                
                arr = curr_t + travel
                
                # Window
                if arr > order.window_end:
                    delay_sum += (arr - order.window_end)
                    start_s = arr
                else:
                    start_s = max(arr, order.window_start)
                
                curr_t = start_s + order.duration
            
            if delay_sum < best_delay:
                best_delay = delay_sum
            if best_delay == 0: break
            
        c_rent = self.family.rental_cost
        c_fuel = self.family.fuel_cost * total_dist_manhattan
        
        # 3. Radius
        c_rad = 0.0
        if len(self.orders) > 1:
            # Full Euclidean Check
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
        return (base_cost, best_delay, c_cap)

    def invalidate_cache(self):
        self._cached_metrics = None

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

def get_fleets_for_n_trucks(families, orders, n_target, top_n=2):
    """Smart Fleet Selection from v31"""
    total_weight = sum(o.weight for o in orders)
    candidates = []
    
    iterable = itertools.combinations_with_replacement(families, n_target)
    
    valid_mixes = []
    for mix_tuple in iterable:
        mix = list(mix_tuple)
        cap = sum(f.max_capacity for f in mix)
        
        # Must fit weight
        if cap >= total_weight:
            cost = sum(f.rental_cost for f in mix)
            # Sort trucks by capacity inside the fleet (biggest first usually helps packing)
            mix.sort(key=lambda f: f.max_capacity, reverse=True)
            valid_mixes.append((cost, mix))
            
    # Sort by cheapest rental
    valid_mixes.sort(key=lambda x: x[0])
    
    seen_hashes = set()
    for cost, mix in valid_mixes:
        h = tuple(sorted([f.id for f in mix]))
        if h not in seen_hashes:
            candidates.append(mix)
            seen_hashes.add(h)
        if len(candidates) >= top_n: break
        
    return candidates

# --- SOLVER UTILS ---
def get_cost_score(sol, penalty_mult=1.0):
    c_base = 0.0
    c_delay = 0.0
    c_cap = 0.0
    for r in sol:
        if not r.orders: continue
        b, d, c = r.calculate_metrics()
        c_base += b
        c_delay += d
        c_cap += c
    # Metric for optimization (Weighted Sum)
    # 50.0 is base penalty for delay per second
    # 1.0 is base penalty for capacity per kg
    score = c_base + (c_delay * 50.0 * penalty_mult) + (c_cap * 100.0 * penalty_mult)
    return score, c_base, c_delay, c_cap

def generate_initial_sol(fleet, orders, depot):
    # Regret Insertion with Randomness
    routes = [Route(f, depot) for f in fleet]
    unassigned = list(orders)
    random.shuffle(unassigned)
    
    while unassigned:
        best_o_idx = -1
        max_regret = -1
        best_ins = None
        
        for i, o in enumerate(unassigned):
            costs = []
            for r_idx, r in enumerate(routes):
                best_pos_cost = float('inf')
                best_pos = -1
                
                # Check Cap soft
                if not r.orders:
                    # To empty route
                    d = abs(depot.x - o.x) + abs(depot.y - o.y)
                    best_pos_cost = d
                    best_pos = 0
                else:
                    for p in range(len(r.orders)+1):
                        prev = r.orders[p-1] if p>0 else depot
                        curr = r.orders[p] if p<len(r.orders) else depot
                        added = (abs(prev.x-o.x)+abs(prev.y-o.y)) + (abs(o.x-curr.x)+abs(o.y-curr.y)) - (abs(prev.x-curr.x)+abs(prev.y-curr.y))
                        if added < best_pos_cost:
                            best_pos_cost = added
                            best_pos = p
                
                costs.append((best_pos_cost, r_idx, best_pos))
            
            costs.sort(key=lambda x: x[0])
            if len(costs) >= 2:
                regret = costs[1][0] - costs[0][0]
            else:
                regret = costs[0][0]
            
            # Add noise to regret to diversify
            regret *= random.uniform(0.8, 1.2)
            
            if regret > max_regret:
                max_regret = regret
                best_o_idx = i
                best_ins = costs[0]
        
        o = unassigned.pop(best_o_idx)
        _, r_i, p_i = best_ins
        routes[r_i].orders.insert(p_i, o)
        routes[r_i].total_weight += o.weight
        routes[r_i].invalidate_cache()
        
    return routes

# --- LNS OPERATORS ---
def destroy_random(sol, n_remove):
    removed = []
    active_routes = [r for r in sol if r.orders]
    if not active_routes: return removed
    
    all_orders = []
    for r in active_routes:
        for o in r.orders:
            all_orders.append((r, o))
            
    if n_remove > len(all_orders): n_remove = len(all_orders)
    
    targets = random.sample(all_orders, n_remove)
    for r, o in targets:
        r.orders.remove(o)
        r.total_weight -= o.weight
        r.invalidate_cache()
        removed.append(o)
    return removed

def repair_regret(sol, removed, depot, noise=0.0):
    random.shuffle(removed)
    
    while removed:
        best_o_idx = -1
        max_regret = -1
        best_ins = None
        
        for i, o in enumerate(removed):
            costs = []
            for r_idx, r in enumerate(sol):
                best_pos_cost = float('inf')
                best_pos = -1
                
                # Check soft cap status
                # If adding this order breaks cap, add penalty
                # We calculate "Insertion Cost" as Distance + Penalty
                
                is_cap_ok = (r.total_weight + o.weight <= r.family.max_capacity)
                
                if not r.orders:
                    val = (abs(depot.x - o.x) + abs(depot.y - o.y))
                    if not is_cap_ok: val += 100000
                    best_pos_cost = val
                    best_pos = 0
                else:
                    for p in range(len(r.orders)+1):
                        prev = r.orders[p-1] if p>0 else depot
                        curr = r.orders[p] if p<len(r.orders) else depot
                        added = (abs(prev.x-o.x)+abs(prev.y-o.y)) + (abs(o.x-curr.x)+abs(o.y-curr.y)) - (abs(prev.x-curr.x)+abs(prev.y-curr.y))
                        if not is_cap_ok: added += 100000
                        
                        if added < best_pos_cost:
                            best_pos_cost = added
                            best_pos = p
                
                costs.append((best_pos_cost, r_idx, best_pos))
            
            costs.sort(key=lambda x: x[0])
            if len(costs) >= 2:
                regret = costs[1][0] - costs[0][0]
            else:
                regret = 999999
            
            regret *= random.uniform(1.0 - noise, 1.0 + noise)
            
            if regret > max_regret:
                max_regret = regret
                best_o_idx = i
                best_ins = costs[0]
                
        o = removed.pop(best_o_idx)
        _, r_i, p_i = best_ins
        sol[r_i].orders.insert(p_i, o)
        sol[r_i].total_weight += o.weight
        sol[r_i].invalidate_cache()

def save_sol(sol, fname):
    active = [r for r in sol if r.orders]
    maxlen = max(len(r.orders) for r in active) if active else 0
    head = ['family'] + [f'order_{i+1}' for i in range(maxlen)]
    with open(fname, 'w') as f:
        f.write(','.join(head)+'\n')
        for r in active:
            line = [str(r.family.id)] + [str(o.id) for o in r.orders] + ['']*(maxlen-len(r.orders))
            f.write(','.join(line)+'\n')

# --- MAIN LOOP ---
def main():
    print("=== CALIFRAIS v34 (Hydraulic Press + Smart Fleet) ===")
    
    for inst_id, target_n, duration in TARGETS:
        print(f"\n>>> TARGET: Instance {inst_id} | Force N={target_n} | Time={duration}s")
        
        fams, orders, depot = load_data(inst_id)
        if not fams: continue
        
        # 1. SMART FLEET SELECTION
        # Use v31 logic to find the 2 cheapest fleets that fit the weight
        candidate_fleets = get_fleets_for_n_trucks(fams, orders, target_n, top_n=2)
        
        if not candidate_fleets:
            print("   -> Impossible to fit weight in this N. Skipping.")
            continue
            
        best_g_cost = float('inf')
        start_time = time.time()
        
        for f_idx, fleet in enumerate(candidate_fleets):
            # Calculate time per fleet
            time_remaining = (start_time + duration) - time.time()
            if time_remaining < 10: break
            
            # Allocate half remaining time to this fleet (if 2 fleets)
            fleet_dur = time_remaining / (len(candidate_fleets) - f_idx)
            
            print(f"   Fleet Mix {f_idx+1}: {[f.id for f in fleet]} | Rent: {sum(f.rental_cost for f in fleet):.1f}")
            
            # Init
            curr_sol = generate_initial_sol(fleet, orders, depot)
            curr_score, c_base, c_d, c_c = get_cost_score(curr_sol)
            
            temp = curr_score * 0.1
            best_local_clean = float('inf')
            
            end_f_time = time.time() + fleet_dur
            it = 0
            
            while time.time() < end_f_time:
                it += 1
                
                # Feedback every 200 iters
                if it % 200 == 0:
                    status = "VALID" if (c_d == 0 and c_c == 0) else f"INV(D={c_d:.1f}, C={c_c:.1f})"
                    print(f"      Iter {it} | Score: {curr_score:.0f} | Status: {status} | Temp: {temp:.2f}", end='\r')
                
                backup = [copy.deepcopy(r) for r in curr_sol]
                
                # DESTROY (Variable size)
                n_rem = int(len(orders) * random.uniform(0.15, 0.40))
                removed = destroy_random(curr_sol, n_rem)
                
                # REPAIR (Noisy Regret)
                repair_regret(curr_sol, removed, depot, noise=0.1)
                
                new_score, n_base, n_d, n_c = get_cost_score(curr_sol)
                delta = new_score - curr_score
                
                if delta < 0 or random.random() < math.exp(-delta / max(temp, 1e-5)):
                    curr_score = new_score
                    c_d, c_c = n_d, n_c
                    
                    if n_d == 0 and n_c == 0:
                        if n_base < best_local_clean:
                            best_local_clean = n_base
                            print(f"\n      -> VALID HIT: {n_base:.2f}")
                            best_local_sol = copy.deepcopy(curr_sol)
                            # Save immediately
                            if n_base < best_g_cost:
                                best_g_cost = n_base
                                save_sol(best_local_sol, f"{OUTPUT_PREFIX}_{inst_id:02d}.csv")
                                print(f"      *** GLOBAL SAVE ***")
                else:
                    curr_sol = backup
                
                temp *= 0.9995
                
            print(f"\n      Fleet Done. Best Local: {best_local_clean if best_local_clean!=float('inf') else 'None'}")

if __name__ == "__main__":
    main()