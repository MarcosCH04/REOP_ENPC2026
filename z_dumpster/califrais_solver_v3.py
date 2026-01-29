import pandas as pd
import numpy as np
import random
import os
import glob
import time
import sys
import math
from dataclasses import dataclass
from typing import List, Dict, Tuple, Optional
from scipy.cluster.hierarchy import linkage, fcluster

# --- 0. LOGGING HELPER ---

class DualLogger:
    """Writes output to both the terminal and a log file."""
    def __init__(self, filename):
        self.terminal = sys.stdout
        self.log = open(filename, "w", encoding='utf-8')

    def write(self, message):
        self.terminal.write(message)
        self.log.write(message)
        self.log.flush() 

    def flush(self):
        self.terminal.flush()
        self.log.flush()

# --- 1. DATA MODELS ---

@dataclass
class VehicleFamily:
    id: int
    max_capacity: float
    rental_cost: float
    fuel_cost: float
    radius_cost: float
    speed: float
    parking_time: float
    fourier_cos: List[float]
    fourier_sin: List[float]

@dataclass
class Order:
    id: int
    x: float
    y: float
    weight: float
    window_start: float
    window_end: float
    duration: float

class Route:
    def __init__(self, family: VehicleFamily, depot_pos: Tuple[float, float]):
        self.family = family
        self.depot_pos = depot_pos
        self.orders: List[Order] = []
        
    def check_feasibility(self, sequence: List[Order]) -> bool:
        if sum(o.weight for o in sequence) > self.family.max_capacity:
            return False
            
        curr_time = 0.0
        curr_x, curr_y = self.depot_pos
        omega = 2 * np.pi / 86400
        
        for order in sequence:
            dist = abs(order.x - curr_x) + abs(order.y - curr_y)
            tau_ref = (dist / self.family.speed) + self.family.parking_time
            gamma = sum(self.family.fourier_cos[n] * np.cos(n * omega * curr_time) + 
                        self.family.fourier_sin[n] * np.sin(n * omega * curr_time) for n in range(4))
            
            travel_time = tau_ref * gamma
            arrival_time = curr_time + travel_time
            
            if arrival_time > order.window_end:
                return False
                
            start_service = max(arrival_time, order.window_start)
            curr_time = start_service + order.duration
            curr_x, curr_y = order.x, order.y
            
        return True

    def calculate_cost(self, sequence: Optional[List[Order]] = None) -> float:
        seq = sequence if sequence is not None else self.orders
        if not seq:
            return 0.0
            
        cost = self.family.rental_cost
        
        # 1. Fuel Cost (Manhattan Distance)
        full_path = [self.depot_pos] + [(o.x, o.y) for o in seq] + [self.depot_pos]
        dist_m = sum(abs(full_path[i+1][0] - full_path[i][0]) + abs(full_path[i+1][1] - full_path[i][1]) 
                     for i in range(len(full_path)-1))
        cost += self.family.fuel_cost * dist_m
        
        # 2. Radius Cost (Euclidean Diameter * Penalty / 2)
        route_diameter = 0.0
        if len(seq) > 1:
            coords = np.array([(o.x, o.y) for o in seq])
            # Fast vectorized diameter check
            diffs = coords[:, None, :] - coords[None, :, :]
            dists_sq = np.sum(diffs**2, axis=-1)
            route_diameter = np.sqrt(np.max(dists_sq))
            cost += (route_diameter * self.family.radius_cost) / 2
        
        return cost

    def apply_2opt(self):
        improved = True
        while improved:
            improved = False
            best_c = self.calculate_cost()
            n = len(self.orders)
            for i in range(n - 1):
                for j in range(i + 2, n + 1):
                    new_seq = self.orders[:i] + self.orders[i:j][::-1] + self.orders[j:]
                    if self.check_feasibility(new_seq):
                        new_c = self.calculate_cost(new_seq)
                        if new_c < best_c - 1e-4:
                            self.orders, best_c, improved = new_seq, new_c, True
                            break
                if improved: break

# --- 2. SOLVER ENGINE ---

class CalifraisSolver:
    def __init__(self, vehicle_path: str, instance_path: str):
        self.instance_name = os.path.basename(instance_path).replace('.csv', '')
        v_df = pd.read_csv(vehicle_path)
        i_df = pd.read_csv(instance_path)
        RHO, to_rad = 6.371e6, np.pi / 180
        depot_row = i_df[i_df['id'] == 0].iloc[0]
        phi_0, lam_0 = depot_row['latitude'], depot_row['longitude']
        self.depot_pos = (0.0, 0.0)
        
        self.families = {int(r['family']): VehicleFamily(
            int(r['family']), r['max_capacity'], r['rental_cost'], r['fuel_cost'], 
            r['radius_cost'], r['speed'], r['parking_time'], 
            [r[f'fourier_cos_{n}'] for n in range(4)], 
            [r[f'fourier_sin_{n}'] for n in range(4)]
        ) for _, r in v_df.iterrows()}
        
        self.orders = [Order(
            int(r['id']), 
            RHO * np.cos(phi_0 * to_rad) * to_rad * (r['longitude'] - lam_0), 
            RHO * to_rad * (r['latitude'] - phi_0), 
            r['order_weight'], r['window_start'], r['window_end'], r['delivery_duration']
        ) for _, r in i_df.iterrows() if r['id'] != 0]
        
        self.order_map = {o.id: o for o in self.orders}

    # --- IO HELPERS ---

    def save_solution_to_disk(self, state: List[Tuple[int, List[int]]], suffix="_autosave"):
        try:
            filename = f"solutions/{self.instance_name}{suffix}.csv"
            if not os.path.exists('solutions'):
                os.makedirs('solutions')

            max_len = max(len(oids) for _, oids in state) if state else 0
            cols = ['family'] + [f'order_{i+1}' for i in range(max_len)]
            
            rows = []
            for fid, oids in state:
                row = [fid] + oids + [''] * (max_len - len(oids))
                rows.append(row)
                
            pd.DataFrame(rows, columns=cols).to_csv(filename, index=False)
            print(f"  [System] Saved: {filename}")
        except Exception as e:
            print(f"  [System] Save failed: {e}")

    def load_solution(self, solution_path: str) -> List[Route]:
        print(f"Loading warm start from {solution_path}...")
        try:
            df = pd.read_csv(solution_path)
            routes = []
            order_cols = [c for c in df.columns if 'order_' in c]
            
            used_orders = set()
            for _, row in df.iterrows():
                fam_id = int(row['family'])
                route_orders = []
                for col in order_cols:
                    if pd.notna(row[col]) and row[col] != '':
                        oid = int(row[col])
                        if oid in self.order_map:
                            route_orders.append(self.order_map[oid])
                            used_orders.add(oid)
                
                if route_orders:
                    new_route = Route(self.families[fam_id], self.depot_pos)
                    new_route.orders = route_orders
                    routes.append(new_route)
            
            all_ids = set(self.order_map.keys())
            missing = all_ids - used_orders
            if missing:
                print(f"Warning: Missing orders {missing}. Inserting...")
                for oid in missing:
                    o = self.order_map[oid]
                    nr = Route(self.families[3], self.depot_pos); nr.orders.append(o)
                    routes.append(nr)

            print(f"Loaded {len(routes)} routes.")
            return routes
        except Exception as e:
            print(f"Failed to load solution: {e}")
            return []

    # --- ADVANCED HEURISTICS ---

    def ruin_radial(self, routes: List[Route], fraction: float = 0.2) -> List[Order]:
        """Removes a 'ball' of orders around a random seed."""
        all_orders = [o for r in routes for o in r.orders]
        if not all_orders: return []
        
        n_remove = max(1, int(len(all_orders) * fraction))
        seed = random.choice(all_orders)
        
        all_orders.sort(key=lambda o: (o.x - seed.x)**2 + (o.y - seed.y)**2)
        removed = all_orders[:n_remove]
        
        for r in routes:
            r.orders = [o for o in r.orders if o not in removed]
        return removed

    def repair_regret(self, routes: List[Route], removed_orders: List[Order]):
        """Regret-2 Insertion logic."""
        cheapest_fam = min(self.families.values(), key=lambda f: f.rental_cost)
        
        while removed_orders:
            best_insertions = {} 
            routes.append(Route(cheapest_fam, self.depot_pos))
            
            for o in removed_orders:
                options = []
                for r_idx, r in enumerate(routes):
                    if sum(x.weight for x in r.orders) + o.weight > r.family.max_capacity:
                        continue
                        
                    curr_c = r.calculate_cost()
                    best_pos_in_route = -1
                    min_inc = float('inf')
                    
                    for p in range(len(r.orders)+1):
                        test = r.orders[:p] + [o] + r.orders[p:]
                        if r.check_feasibility(test):
                            inc = r.calculate_cost(test) - curr_c
                            if inc < min_inc:
                                min_inc, best_pos_in_route = inc, p
                    
                    if best_pos_in_route != -1:
                        options.append((min_inc, r_idx, best_pos_in_route))
                
                options.sort() # Sort by cost increase
                best_insertions[o.id] = options

            max_regret = -1
            best_order = None
            best_move = None 
            
            for o in removed_orders:
                opts = best_insertions.get(o.id, [])
                if not opts: continue
                
                regret = float('inf') if len(opts) == 1 else opts[1][0] - opts[0][0]
                if regret > max_regret:
                    max_regret, best_order, best_move = regret, o, (opts[0][1], opts[0][2])
            
            if best_order:
                r_idx, pos = best_move
                routes[r_idx].orders.insert(pos, best_order)
                removed_orders.remove(best_order)
            else:
                # Emergency fallback
                if removed_orders:
                    o = removed_orders.pop(0)
                    nr = Route(self.families[3], self.depot_pos); nr.orders.append(o)
                    routes.append(nr)
            
            routes[:] = [r for r in routes if r.orders]

    # --- VND OPERATORS ---

    def optimize_vehicle_type(self, route: Route) -> bool:
        """Tries to switch the route to a cheaper vehicle family."""
        current_cost = route.calculate_cost()
        sorted_fams = sorted(self.families.values(), key=lambda f: f.rental_cost)
        
        for fam in sorted_fams:
            if fam.id == route.family.id: continue
            
            test_route = Route(fam, self.depot_pos)
            if sum(o.weight for o in route.orders) > fam.max_capacity: continue

            if test_route.check_feasibility(route.orders):
                new_cost = test_route.calculate_cost(route.orders)
                if new_cost < current_cost - 1e-3:
                    route.family = fam
                    return True
        return False

    def swap_inter_route(self, routes: List[Route]) -> bool:
        for i in range(len(routes)):
            for j in range(i + 1, len(routes)):
                r1, r2 = routes[i], routes[j]
                for idx1, o1 in enumerate(r1.orders):
                    for idx2, o2 in enumerate(r2.orders):
                        w1 = sum(o.weight for o in r1.orders) - o1.weight + o2.weight
                        w2 = sum(o.weight for o in r2.orders) - o2.weight + o1.weight
                        if w1 > r1.family.max_capacity or w2 > r2.family.max_capacity: continue

                        seq1 = r1.orders[:idx1] + [o2] + r1.orders[idx1+1:]
                        seq2 = r2.orders[:idx2] + [o1] + r2.orders[idx2+1:]
                        
                        if r1.check_feasibility(seq1) and r2.check_feasibility(seq2):
                            old_cost = r1.calculate_cost() + r2.calculate_cost()
                            new_cost = r1.calculate_cost(seq1) + r2.calculate_cost(seq2)
                            if new_cost < old_cost - 1e-3:
                                r1.orders, r2.orders = seq1, seq2
                                return True
        return False

    def two_opt_star(self, routes: List[Route]) -> bool:
        for i in range(len(routes)):
            for j in range(i + 1, len(routes)):
                r1, r2 = routes[i], routes[j]
                for idx1 in range(1, len(r1.orders)):
                    for idx2 in range(1, len(r2.orders)):
                        h1, t1 = r1.orders[:idx1], r1.orders[idx1:]
                        h2, t2 = r2.orders[:idx2], r2.orders[idx2:]
                        
                        s1 = h1 + t2
                        s2 = h2 + t1
                        
                        if sum(o.weight for o in s1) > r1.family.max_capacity: continue
                        if sum(o.weight for o in s2) > r2.family.max_capacity: continue
                        
                        if r1.check_feasibility(s1) and r2.check_feasibility(s2):
                            if r1.calculate_cost(s1) + r2.calculate_cost(s2) < r1.calculate_cost() + r2.calculate_cost() - 1e-3:
                                r1.orders, r2.orders = s1, s2
                                return True
        return False

    def relocate_step(self, routes: List[Route]) -> bool:
        best_imp = 0
        best_move = None
        for i, r_src in enumerate(routes):
            for idx, order in enumerate(r_src.orders):
                for j, r_dst in enumerate(routes):
                    if i == j: continue
                    if sum(o.weight for o in r_dst.orders) + order.weight > r_dst.family.max_capacity: continue
                    
                    for p in range(len(r_dst.orders)+1):
                        test_dst = r_dst.orders[:p] + [order] + r_dst.orders[p:]
                        if r_dst.check_feasibility(test_dst):
                            test_src = r_src.orders[:idx] + r_src.orders[idx+1:]
                            gain = (r_src.calculate_cost() + r_dst.calculate_cost()) - \
                                   (r_src.calculate_cost(test_src) + r_dst.calculate_cost(test_dst))
                            if gain > best_imp + 1e-3:
                                best_imp, best_move = gain, (i, j, idx, p)
        if best_move:
            i, j, idx, p = best_move
            order = routes[i].orders[idx]
            routes[i].orders.pop(idx)
            routes[j].orders.insert(p, order)
            return True
        return False

    def local_search_VND(self, routes: List[Route], fixed_type: bool = False):
        keep_improving = True
        while keep_improving:
            keep_improving = False
            
            for r in routes:
                old_c = r.calculate_cost()
                r.apply_2opt()
                if r.calculate_cost() < old_c - 1e-3: keep_improving = True
                if not fixed_type and self.optimize_vehicle_type(r): keep_improving = True

            if self.relocate_step(routes): 
                keep_improving = True
                continue
            
            if self.swap_inter_route(routes):
                keep_improving = True
                continue

            if self.two_opt_star(routes):
                keep_improving = True
                continue
                
            routes[:] = [r for r in routes if r.orders]

    # --- PIPELINE ---

    def generate_initial_solution(self, family_id: int, threshold: float) -> List[Route]:
        coords = np.array([[o.x, o.y] for o in self.orders])
        Z = linkage(coords, method='ward')
        labels = fcluster(Z, threshold, criterion='distance')
        clusters = {}
        for idx, lbl in enumerate(labels): clusters.setdefault(lbl, []).append(self.orders[idx])
        
        routes = []
        target_fam = self.families[family_id]
        
        for subset in clusters.values():
            un = sorted(subset, key=lambda o: o.window_start)
            while un:
                seed = un.pop(0)
                curr = Route(target_fam, self.depot_pos)
                curr.orders.append(seed)
                while True:
                    best_ins, min_inc = None, float('inf')
                    for o in un:
                        if sum(x.weight for x in curr.orders) + o.weight > target_fam.max_capacity: continue
                        for p in range(len(curr.orders)+1):
                            t = curr.orders[:p] + [o] + curr.orders[p:]
                            if curr.check_feasibility(t):
                                inc = curr.calculate_cost(t) - curr.calculate_cost()
                                if inc < min_inc: min_inc, best_ins = inc, (o, p)
                    if best_ins: 
                        o, p = best_ins; curr.orders.insert(p, o); un.remove(o)
                    else: break
                routes.append(curr)
        return routes

    def run_pipeline(self, warm_start_path: str = None, threshold=5000, lns_iters=3000, save_interval=300):
        start_t = time.time()
        last_save = start_t
        
        # 1. CHAMPIONSHIP SPRINT RACE
        routes = []
        if warm_start_path and os.path.exists(warm_start_path):
            routes = self.load_solution(warm_start_path)
        else:
            print("--- STARTING CHAMPIONSHIP (SPRINT RACE) ---")
            best_init_cost = float('inf')
            best_init_routes = []
            
            for fam_id in self.families:
                print(f"  [Qualifier] Testing Family {fam_id}...", end=" ", flush=True)
                
                # A. Generate Greedy
                test_routes = self.generate_initial_solution(fam_id, threshold)
                
                # B. Sprint Optimization (200 iters)
                for _ in range(200):
                    removed = self.ruin_radial(test_routes, 0.3)
                    # Note: We keep empty routes to maintain fleet size in sprint
                    self.repair_regret(test_routes, removed)
                    self.local_search_VND(test_routes, fixed_type=True)
                
                cost = sum(r.calculate_cost() for r in test_routes)
                print(f"Sprint Score: {cost:.2f}")
                
                if cost < best_init_cost:
                    best_init_cost = cost
                    # Create a true deep copy of the best routes
                    best_init_routes = [(r.family.id, [o.id for o in r.orders]) for r in test_routes]
            
            # Reconstruct Winner
            print(f"  >> WINNER: Family {best_init_routes[0][0]} (Cost {best_init_cost:.2f})")
            routes = []
            for fid, oids in best_init_routes:
                nr = Route(self.families[fid], self.depot_pos)
                nr.orders = [self.order_map[oid] for oid in oids]
                routes.append(nr)

        # 2. MAIN OPTIMIZATION LOOP
        best_c = sum(r.calculate_cost() for r in routes)
        best_state = [(r.family.id, [o.id for o in r.orders]) for r in routes]
        T = 200.0
        alpha = 0.99
        
        print(f"Starting Main LNS Optimization from {best_c:.2f}...")
        
        for i in range(lns_iters):
            if time.time() - last_save > save_interval:
                self.save_solution_to_disk(best_state)
                last_save = time.time()

            backup = [(r.family.id, [o.id for o in r.orders]) for r in routes]

            # Main Ruin (Allows empty route cleanup)
            if random.random() < 0.4: 
                removed = self.ruin_radial(routes, 0.3)
            else:
                all_o = [o for r in routes for o in r.orders]
                removed = random.sample(all_o, max(1, int(len(all_o) * 0.3)))
                for r in routes: r.orders = [o for o in r.orders if o not in removed]

            routes[:] = [r for r in routes if r.orders] 

            # Repair
            self.repair_regret(routes, removed)

            # Local Search (Allow hybrids now: fixed_type=False)
            self.local_search_VND(routes, fixed_type=False)

            curr_c = sum(r.calculate_cost() for r in routes)
            delta = curr_c - best_c
            
            accepted = False
            if delta < -0.01: accepted = True
            elif random.random() < math.exp(-delta / T): accepted = True
            
            if accepted:
                if delta < -0.01:
                    best_c = curr_c
                    best_state = [(r.family.id, [o.id for o in r.orders]) for r in routes]
                    print(f"  Iter {i}: NEW BEST {best_c:.2f}")
            else:
                routes = []
                for fid, oids in backup:
                    nr = Route(self.families[fid], self.depot_pos)
                    nr.orders = [self.order_map[oid] for oid in oids]
                    routes.append(nr)
            
            T = max(0.1, T * alpha)

        print(f"[{self.instance_name}] Final: {best_c:.2f} ({time.time()-start_t:.1f}s)\n")
        self.save_solution_to_disk(best_state, suffix="")
        return self.load_solution(f"solutions/{self.instance_name}.csv")

# --- MAIN EXECUTION ---
if __name__ == "__main__":
    sys.stdout = DualLogger("execution_log.txt")
    sys.stderr = sys.stdout 
    random.seed(42)
    
    # Run Batch Example:
    # for f_path in glob.glob('instance_*.csv'):
    #     solver = CalifraisSolver('vehicles.csv', f_path)
    #     solver.run_pipeline(warm_start_path=None, lns_iters=3000, save_interval=300)
    
    if os.path.exists('instance_02.csv'):
        solver = CalifraisSolver('vehicles.csv', 'instance_02.csv')
        solver.run_pipeline(warm_start_path=None, lns_iters=3000, save_interval=300)