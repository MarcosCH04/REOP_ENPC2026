import pandas as pd
import numpy as np
import math
import random
import time
import sys
import os
import multiprocessing
import copy
from numba import jit

# ==========================================
#   CALIFRAIS BENCHMARKER V75: FEASIBLE START
#   Uses "Safe Fleets" to guarantee valid starting curves
# ==========================================

OUTPUT_FILE = "benchmark_convergence.csv"
RUNTIME_SECONDS = 600  # 10 Minutes

# CONFIGURATION: SAFE FLEETS
# We give MORE trucks than needed so the solver starts valid (Green)
# Then it optimizes the routing (Reduces Cost).
BENCHMARK_CONFIG = {
    # Instance 04 (Small): Needs ~5 trucks. We give 12 Fast Trucks.
    'instance_04.csv': [3] * 12,
    
    # Instance 07 (Medium): Needs ~12 trucks. We give 20 Fast Trucks.
    'instance_07.csv': [3] * 20
}

RHO = 6.371e6

@jit(nopython=True)
def fast_primitive_math(t, a0, a1, a2, a3, b1, b2, b3):
    omega = 2 * math.pi / 86400
    val = a0 * t
    kw1 = omega; val += (a1 * math.sin(kw1 * t) - b1 * math.cos(kw1 * t)) / kw1
    kw2 = 2 * omega; val += (a2 * math.sin(kw2 * t) - b2 * math.cos(kw2 * t)) / kw2
    kw3 = 3 * omega; val += (a3 * math.sin(kw3 * t) - b3 * math.cos(kw3 * t)) / kw3
    return val

class VehicleFamily:
    def __init__(self, row):
        self.id = int(row['family']); self.max_capacity = float(row['max_capacity'])
        self.speed = float(row['speed']); self.rental_cost = float(row['rental_cost'])
        self.fuel_cost = float(row['fuel_cost']); self.radius_cost = float(row['radius_cost'])
        self.parking_time = float(row['parking_time'])
        self.a0 = float(row['fourier_cos_0']); self.a1 = float(row['fourier_cos_1'])
        self.a2 = float(row['fourier_cos_2']); self.a3 = float(row['fourier_cos_3'])
        self.b1 = float(row['fourier_sin_1']); self.b2 = float(row['fourier_sin_2']); self.b3 = float(row['fourier_sin_3'])

    def get_travel_time(self, start_t, distance):
        ref_driving_time = distance / self.speed
        t_end_ref = start_t + ref_driving_time
        val_end = fast_primitive_math(t_end_ref, self.a0, self.a1, self.a2, self.a3, self.b1, self.b2, self.b3)
        val_start = fast_primitive_math(start_t, self.a0, self.a1, self.a2, self.a3, self.b1, self.b2, self.b3)
        return (val_end - val_start) + self.parking_time

class Order:
    def __init__(self, row, depot_lat):
        self.id = int(row['id']); self.weight = float(row['order_weight']) if pd.notna(row['order_weight']) else 0.0
        self.window_end = float(row['window_end']) if pd.notna(row['window_end']) else 172800.0
        self.window_start = float(row['window_start']) if pd.notna(row['window_start']) else 0.0
        self.duration = float(row['delivery_duration']) if pd.notna(row['delivery_duration']) else 0.0
        self.lat = float(row['latitude']); self.lon = float(row['longitude'])
        self.x = RHO * math.cos(math.radians(depot_lat)) * math.radians(self.lon)
        self.y = RHO * math.radians(self.lat)

class Route:
    def __init__(self, family, depot):
        self.family = family; self.orders = []; self.total_weight = 0.0; self.depot = depot
        self._cached_metrics = None 

    def calculate_metrics(self):
        if self._cached_metrics is not None: return self._cached_metrics
        possible_starts = range(0, 3601, 60); best_delay = float('inf')
        dists = []; curr = self.depot
        for o in self.orders:
            d = abs(curr.x - o.x) + abs(curr.y - o.y); dists.append(d); curr = o
        dists.append(abs(curr.x - self.depot.x) + abs(curr.y - self.depot.y))
        total_dist_manhattan = sum(dists)
        
        for start_t in possible_starts:
            curr_t = start_t; total_delay = 0.0
            for i, order in enumerate(self.orders):
                travel = self.family.get_travel_time(curr_t, dists[i])
                arrival = curr_t + travel
                if arrival > order.window_end: total_delay += (arrival - order.window_end); start_service = arrival
                else: start_service = max(arrival, order.window_start)
                curr_t = start_service + order.duration
            if total_delay < best_delay: best_delay = total_delay; 
            if best_delay == 0.0: break 
        
        c_rental = self.family.rental_cost; c_fuel = self.family.fuel_cost * total_dist_manhattan; c_radius = 0.0
        if len(self.orders) > 1:
            coords = [(o.x, o.y) for o in self.orders]
            max_diam = 0.0
            for i in range(len(coords)):
                for j in range(i + 1, len(coords)):
                    dx = coords[i][0] - coords[j][0]; dy = coords[i][1] - coords[j][1]
                    d = math.sqrt(dx*dx + dy*dy)
                    if d > max_diam: max_diam = d
            c_radius = self.family.radius_cost * (0.5 * max_diam)
        
        self._cached_metrics = (c_rental + c_fuel + c_radius, best_delay)
        return self._cached_metrics
    
    def invalidate_cache(self): self._cached_metrics = None

def get_penalized_cost(solution, penalty_weight):
    total_base = 0.0; total_delay = 0.0; total_cap = 0.0
    for r in solution:
        if len(r.orders) == 0: continue
        if r.total_weight > r.family.max_capacity: total_cap += (r.total_weight - r.family.max_capacity)
        base, delay = r.calculate_metrics()
        total_base += base; total_delay += delay
    # Heavy penalty for capacity to force validity, medium for time
    return total_base + (total_delay * penalty_weight) + (total_cap * 50000.0), total_base, total_delay

def destroy_solution(solution):
    total_orders = sum(len(r.orders) for r in solution)
    target_remove = random.randint(3, 10)
    new_sol = [Route(r.family, r.depot) for r in solution]
    for i, r in enumerate(solution): new_sol[i].orders = list(r.orders); new_sol[i].total_weight = r.total_weight
    all_assigned = []
    for r_idx, r in enumerate(new_sol):
        for o_idx, order in enumerate(r.orders): all_assigned.append((r_idx, o_idx))
    if len(all_assigned) < target_remove: target_remove = len(all_assigned)
    to_remove = random.sample(all_assigned, target_remove)
    to_remove.sort(key=lambda x: (x[0], x[1]), reverse=True)
    removed_orders = []
    for r_idx, o_idx in to_remove:
        order = new_sol[r_idx].orders.pop(o_idx)
        new_sol[r_idx].total_weight -= order.weight
        removed_orders.append(order)
        new_sol[r_idx].invalidate_cache()
    return new_sol, removed_orders

def repair_solution(solution, unassigned):
    routes = solution
    while unassigned:
        best_order_idx = -1; max_regret = -1; best_insertion = None 
        for i, order in enumerate(unassigned):
            costs = []
            for r_idx, route in enumerate(routes):
                if route.total_weight + order.weight > route.family.max_capacity: continue
                best_r_cost = float('inf'); best_r_pos = -1
                for pos in range(len(route.orders) + 1):
                    prev = route.orders[pos-1] if pos > 0 else route.depot
                    curr = route.orders[pos] if pos < len(route.orders) else route.depot
                    dist_inc = (abs(prev.x - order.x) + abs(prev.y - order.y) + abs(order.x - curr.x) + abs(order.y - curr.y) - (abs(prev.x - curr.x) + abs(prev.y - curr.y)))
                    if dist_inc < best_r_cost: best_r_cost = dist_inc; best_r_pos = pos
                if best_r_pos != -1: costs.append((best_r_cost, r_idx, best_r_pos))
            costs.sort(key=lambda x: x[0])
            if not costs: 
                # Panic insert: Force into first route to avoid crash (will be penalized later)
                routes[0].orders.append(order); routes[0].total_weight += order.weight; routes[0].invalidate_cache(); unassigned.pop(i); break
            
            regret = costs[1][0] - costs[0][0] if len(costs) > 1 else 99999
            if regret > max_regret: max_regret = regret; best_order_idx = i; best_insertion = costs[0]
        
        if best_order_idx != -1:
            order = unassigned.pop(best_order_idx); _, r_idx, pos = best_insertion
            routes[r_idx].orders.insert(pos, order); routes[r_idx].total_weight += order.weight; routes[r_idx].invalidate_cache()
    return routes

def run_benchmark(args):
    inst_name, fleet_ids = args
    script_dir = os.path.dirname(os.path.abspath(__file__))
    file_path = os.path.join(script_dir, inst_name)
    vehicles_path = os.path.join(script_dir, 'vehicles.csv')
    
    v_df = pd.read_csv(vehicles_path)
    families = [VehicleFamily(row) for _, row in v_df.iterrows()]
    fam_map = {f.id: f for f in families}
    fleet_objs = [fam_map[fid] for fid in fleet_ids]
    i_df = pd.read_csv(file_path); depot_row = i_df.iloc[0]; depot = Order(depot_row, depot_row['latitude'])
    orders = [Order(row, depot_row['latitude']) for _, row in i_df.iloc[1:].iterrows()]
    
    start_time = time.time()
    curr_sol = repair_solution([Route(f, depot) for f in fleet_objs], list(orders))
    penalty_weight = 1.0
    best_cost = float('inf')
    logs = []
    
    print(f"[{inst_name}] Benchmark Running...")
    
    while time.time() - start_time < RUNTIME_SECONDS:
        curr_score, curr_base, curr_delay = get_penalized_cost(curr_sol, penalty_weight)
        
        if curr_score < best_cost:
            best_cost = curr_score
            elapsed = time.time() - start_time
            is_feasible = (curr_delay == 0)
            logs.append(f"{inst_name},{elapsed:.2f},{int(curr_base)},{is_feasible}\n")
            # PRINT TO CONSOLE SO USER SEES IT
            print(f"[{inst_name}] T={elapsed:.1f}s | Cost={int(curr_base)} | Valid={is_feasible}")

        new_sol, removed = destroy_solution(curr_sol)
        new_sol = repair_solution(new_sol, removed)
        new_score, _, _ = get_penalized_cost(new_sol, penalty_weight)
        if new_score < curr_score: curr_sol = new_sol
        
        # Slow penalty ramp
        if curr_delay > 0: penalty_weight *= 1.01
        
    return logs

def main():
    script_dir = os.path.dirname(os.path.abspath(__file__))
    os.chdir(script_dir)
    print(f"--- BENCHMARK V75: SAFETY MODE ---")
    tasks = [(k, v) for k, v in BENCHMARK_CONFIG.items()]
    results = []
    with multiprocessing.Pool(len(tasks)) as pool:
        for log_list in pool.map(run_benchmark, tasks):
            results.extend(log_list)
    with open(OUTPUT_FILE, 'w') as f:
        f.write("Instance,Time_Seconds,Cost,Feasible\n")
        for line in results: f.write(line)
    print(f"Saved to {OUTPUT_FILE}")

if __name__ == "__main__":
    multiprocessing.freeze_support()
    main()