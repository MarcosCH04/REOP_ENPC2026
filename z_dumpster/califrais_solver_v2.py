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
        
        # 2. Radius Cost (Diameter * Penalty / 2)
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

    def apply_3opt(self):
        # Limited 3-opt for speed
        improved = True
        while improved:
            improved = False
            best_c = self.calculate_cost()
            n = len(self.orders)
            if n < 3 or n > 25: return 

            for i in range(n - 2):
                for j in range(i + 1, n - 1):
                    for k in range(j + 1, n):
                        A, B, C = self.orders[:i+1], self.orders[i+1:j+1], self.orders[j+1:k+1]
                        D = self.orders[k+1:]
                        moves = [A + B + C[::-1] + D, A + C + B + D, A + B[::-1] + C + D]
                        for new_seq in moves:
                            if self.check_feasibility(new_seq):
                                new_c = self.calculate_cost(new_seq)
                                if new_c < best_c - 1e-4:
                                    self.orders, best_c, improved = new_seq, new_c, True
                                    break
                        if improved: break
                    if improved: break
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

    def save_solution_to_disk(self, state: List[Tuple[int, List[int]]], suffix="_autosave"):
        """Saves the current state list to a CSV file immediately."""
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
            print(f"  [System] Quicksave successful: {filename}")
        except Exception as e:
            print(f"  [System] Quicksave failed: {e}")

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
            
            # Missing order logic (same as before)
            all_ids = set(self.order_map.keys())
            missing = all_ids - used_orders
            if missing:
                print(f"Warning: Solution is missing orders {missing}. Inserting...")
                for oid in missing:
                    o = self.order_map[oid]
                    nr = Route(self.families[3], self.depot_pos); nr.orders.append(o)
                    routes.append(nr)

            print(f"Loaded {len(routes)} routes.")
            return routes
        except Exception as e:
            print(f"Failed to load solution: {e}")
            return []

    # ... (Keep ruin_radial, repair_regret, and local_search as they were) ...
    # I am omitting them here for brevity, but they should remain in the class.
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

    def repair_regret(self, routes: List[Route], removed_orders: List[Order], k: int = 2):
        cheapest_fam = min(self.families.values(), key=lambda f: f.rental_cost)
        while removed_orders:
            best_insertions = {} 
            routes.append(Route(cheapest_fam, self.depot_pos))
            for o in removed_orders:
                options = []
                for r_idx, r in enumerate(routes):
                    if sum(x.weight for x in r.orders) + o.weight > r.family.max_capacity: continue
                    curr_c = r.calculate_cost()
                    for p in range(len(r.orders)+1):
                        test = r.orders[:p] + [o] + r.orders[p:]
                        if r.check_feasibility(test):
                            inc = r.calculate_cost(test) - curr_c
                            options.append((inc, r_idx, p))
                options.sort(key=lambda x: x[0])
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
                if removed_orders:
                    o = removed_orders.pop(0)
                    nr = Route(self.families[3], self.depot_pos); nr.orders.append(o)
                    routes.append(nr)
            routes[:] = [r for r in routes if r.orders]

    # --- ADVANCED LOCAL SEARCH OPERATORS ---

    def optimize_vehicle_type(self, route: Route) -> bool:
        """Tries to switch the route to a cheaper vehicle family."""
        current_cost = route.calculate_cost()
        best_fam = route.family
        improved = False

        # Sort families by rental cost (cheapest first)
        sorted_fams = sorted(self.families.values(), key=lambda f: f.rental_cost)
        
        for fam in sorted_fams:
            if fam.id == route.family.id: continue
            
            # Create test route with new family
            test_route = Route(fam, self.depot_pos)
            
            # Quick Capacity Check
            if sum(o.weight for o in route.orders) > fam.max_capacity:
                continue

            # Full Feasibility & Cost Check
            if test_route.check_feasibility(route.orders):
                new_cost = test_route.calculate_cost(route.orders)
                if new_cost < current_cost - 1e-3:
                    route.family = fam
                    current_cost = new_cost
                    improved = True
                    # If we found a cheaper valid one, stop (since we sorted by cost)
                    break 
        return improved

    def swap_inter_route(self, routes: List[Route]) -> bool:
        """Exchanges two orders between different routes."""
        improved = False
        for i in range(len(routes)):
            for j in range(i + 1, len(routes)):
                r1, r2 = routes[i], routes[j]
                
                # Iterate over all pairs
                for idx1, o1 in enumerate(r1.orders):
                    for idx2, o2 in enumerate(r2.orders):
                        
                        # Weight capacity pre-check
                        w1_new = sum(o.weight for o in r1.orders) - o1.weight + o2.weight
                        w2_new = sum(o.weight for o in r2.orders) - o2.weight + o1.weight
                        
                        if w1_new > r1.family.max_capacity or w2_new > r2.family.max_capacity:
                            continue

                        # Calculate cost change
                        c1_old = r1.calculate_cost()
                        c2_old = r2.calculate_cost()
                        current_total = c1_old + c2_old
                        
                        # Create temp sequences
                        seq1 = r1.orders[:idx1] + [o2] + r1.orders[idx1+1:]
                        seq2 = r2.orders[:idx2] + [o1] + r2.orders[idx2+1:]
                        
                        if r1.check_feasibility(seq1) and r2.check_feasibility(seq2):
                            new_total = r1.calculate_cost(seq1) + r2.calculate_cost(seq2)
                            
                            if new_total < current_total - 1e-3:
                                r1.orders = seq1
                                r2.orders = seq2
                                return True # Restart search immediately on success
        return False

    def two_opt_star(self, routes: List[Route]) -> bool:
        """Swaps tails between two routes (Inter-route 2-opt)."""
        # This allows splitting two crossing routes into two non-crossing ones
        for i in range(len(routes)):
            for j in range(i + 1, len(routes)):
                r1, r2 = routes[i], routes[j]
                
                # Try all split points
                for idx1 in range(1, len(r1.orders)): # Keep at least 1 in head
                    for idx2 in range(1, len(r2.orders)):
                        
                        head1, tail1 = r1.orders[:idx1], r1.orders[idx1:]
                        head2, tail2 = r2.orders[:idx2], r2.orders[idx2:]
                        
                        # New configuration: Head1 + Tail2, Head2 + Tail1
                        seq1_new = head1 + tail2
                        seq2_new = head2 + tail1
                        
                        # Capacity checks
                        if sum(o.weight for o in seq1_new) > r1.family.max_capacity: continue
                        if sum(o.weight for o in seq2_new) > r2.family.max_capacity: continue
                        
                        # Cost checks
                        curr_total = r1.calculate_cost() + r2.calculate_cost()
                        
                        if r1.check_feasibility(seq1_new) and r2.check_feasibility(seq2_new):
                            new_total = r1.calculate_cost(seq1_new) + r2.calculate_cost(seq2_new)
                            
                            if new_total < curr_total - 1e-3:
                                r1.orders = seq1_new
                                r2.orders = seq2_new
                                return True
        return False

    def local_search_VND(self, routes: List[Route], fixed_type: bool = False):
        """
        Variable Neighborhood Descent.
        Args:
            fixed_type: If True, forbids changing the vehicle family (used for Grid Search).
        """
        keep_improving = True
        while keep_improving:
            keep_improving = False
            
            # 1. Intra-Route Optimization (Cleanup)
            for r in routes:
                old_c = r.calculate_cost()
                r.apply_2opt()
                if r.calculate_cost() < old_c - 1e-3: keep_improving = True
                
                # [FIX] Only optimize vehicle if NOT in fixed mode
                if not fixed_type:
                    if self.optimize_vehicle_type(r): keep_improving = True

            # 2. Relocate
            if self.relocate_step(routes): 
                keep_improving = True
                continue
            
            # 3. Swap
            if self.swap_inter_route(routes):
                keep_improving = True
                continue

            # 4. 2-Opt*
            if self.two_opt_star(routes):
                keep_improving = True
                continue
                
            routes[:] = [r for r in routes if r.orders]

    def relocate_step(self, routes: List[Route]) -> bool:
        """Helper for VND: Performs a single best relocation."""
        best_imp = 0
        best_move = None # (src_idx, dst_idx, order_idx, insert_pos)
        
        for i, r_src in enumerate(routes):
            for idx, order in enumerate(r_src.orders):
                for j, r_dst in enumerate(routes):
                    if i == j: continue
                    if sum(o.weight for o in r_dst.orders) + order.weight > r_dst.family.max_capacity: continue
                    
                    # Try all positions
                    for p in range(len(r_dst.orders)+1):
                        test_dst = r_dst.orders[:p] + [order] + r_dst.orders[p:]
                        if r_dst.check_feasibility(test_dst):
                            # Calculate exact gain
                            test_src = r_src.orders[:idx] + r_src.orders[idx+1:]
                            
                            old_cost = r_src.calculate_cost() + r_dst.calculate_cost()
                            new_cost = r_src.calculate_cost(test_src) + r_dst.calculate_cost(test_dst)
                            
                            gain = old_cost - new_cost
                            if gain > best_imp + 1e-3:
                                best_imp = gain
                                best_move = (i, j, idx, p)
        
        if best_move:
            i, j, idx, p = best_move
            order = routes[i].orders[idx]
            routes[i].orders.pop(idx)
            routes[j].orders.insert(p, order)
            return True
        return False
    
    def run_fleet_grid_search(self):
        print(f"--- STARTING FLEET GRID SEARCH (Finding the 450 solution) ---")
        best_global_cost = float('inf')
        best_global_routes = []
        
        # Try forcing initialization with each vehicle family
        # This prevents the solver from getting lazy with the default "Family 3"
        target_families = sorted(self.families.keys()) # e.g., [1, 2, 3]
        
        for fam_id in target_families:
            print(f"\n[Grid Search] Testing Base Fleet: FAMILY {fam_id} ...")
            
            # 1. Custom Initialization with FORCED Family
            routes = []
            coords = np.array([[o.x, o.y] for o in self.orders])
            Z = linkage(coords, method='ward')
            # Higher threshold to encourage fewer, bigger routes initially
            labels = fcluster(Z, 8000, criterion='distance') 
            clusters = {}
            for idx, lbl in enumerate(labels): clusters.setdefault(lbl, []).append(self.orders[idx])
            
            for subset in clusters.values():
                un = sorted(subset, key=lambda o: o.window_start)
                while un:
                    seed = un.pop(0)
                    # FORCE THE SPECIFIC FAMILY HERE
                    curr = Route(self.families[fam_id], self.depot_pos)
                    curr.orders.append(seed)
                    while True:
                        best_ins, min_inc = None, float('inf')
                        for o in un:
                            for p in range(len(curr.orders)+1):
                                t = curr.orders[:p] + [o] + curr.orders[p:]
                                if curr.check_feasibility(t):
                                    inc = curr.calculate_cost(t) - curr.calculate_cost()
                                    if inc < min_inc: min_inc, best_ins = inc, (o, p)
                        if best_ins: o, p = best_ins; curr.orders.insert(p, o); un.remove(o)
                        else: break
                    routes.append(curr)
            
            # 2. Run a short but intense LNS on this specific fleet structure
            # We use a lower iteration count (1500) because if the fleet is right, 
            # it converges FAST.
            self.local_search_VND(routes, fixed_type=True) # Initial Polish
            
            # LNS Loop (Condensed version of run_pipeline)
            current_best = sum(r.calculate_cost() for r in routes)
            T = 200.0
            for i in range(1000): # Short run
                backup = [(r.family.id, [o.id for o in r.orders]) for r in routes]
                
                # Ruin
                removed = self.ruin_radial(routes, 0.3)
                #routes[:] = [r for r in routes if r.orders]
                
                # Repair (Standard)
                self.repair_regret(routes, removed)
                
                # Optimize & VND
                self.local_search_VND(routes, fixed_type=True)
                
                # IMPORTANT: Allow vehicle switching, but biases remain from start
                #for r in routes: self.optimize_vehicle_type(r)
                
                cost = sum(r.calculate_cost() for r in routes)
                if cost < current_best - 0.01:
                    current_best = cost
                elif random.random() > math.exp(-(cost - current_best)/T):
                    # Revert
                    routes = []
                    for fid, oids in backup:
                        nr = Route(self.families[fid], self.depot_pos)
                        nr.orders = [self.order_map[oid] for oid in oids]
                        routes.append(nr)
                T *= 0.99
            
            print(f"  -> Result for Family {fam_id}: {current_best:.2f}")
            
            if current_best < best_global_cost:
                best_global_cost = current_best
                best_global_routes = [(r.family.id, [o.id for o in r.orders]) for r in routes]
                self.save_solution_to_disk(best_global_routes, suffix=f"_BEST_GRID")

        print(f"\n--- GRID SEARCH WINNER: {best_global_cost:.2f} ---")

    def run_pipeline(self, warm_start_path: str = None, threshold=5000, lns_iters=200, save_interval=900):
        start_t = time.time()
        last_save = start_t
        
        # --- INITIALIZATION ---
        routes = []
        if warm_start_path and os.path.exists(warm_start_path):
            routes = self.load_solution(warm_start_path)
        
        if not routes:
            print("Generating initial solution via clustering...")
            coords = np.array([[o.x, o.y] for o in self.orders])
            Z = linkage(coords, method='ward')
            labels = fcluster(Z, threshold, criterion='distance')
            clusters = {}
            for idx, lbl in enumerate(labels): clusters.setdefault(lbl, []).append(self.orders[idx])
            
            for subset in clusters.values():
                un = sorted(subset, key=lambda o: o.window_start)
                while un:
                    seed = un.pop(0)
                    curr = Route(self.families[3], self.depot_pos); curr.orders.append(seed)
                    while True:
                        best_ins, min_inc = None, float('inf')
                        for o in un:
                            for p in range(len(curr.orders)+1):
                                t = curr.orders[:p] + [o] + curr.orders[p:]
                                if curr.check_feasibility(t):
                                    inc = curr.calculate_cost(t) - curr.calculate_cost()
                                    if inc < min_inc: min_inc, best_ins = inc, (o, p)
                        if best_ins: o, p = best_ins; curr.orders.insert(p, o); un.remove(o)
                        else: break
                    routes.append(curr)

        # Polish Initial
        # Initial Polish
        self.local_search_VND(routes)
        
        best_c = sum(r.calculate_cost() for r in routes)
        best_state = [(r.family.id, [o.id for o in r.orders]) for r in routes]
        print(f"Start Cost (VND): {best_c:.2f}")

        # --- TURBO LNS LOOP ---
        # Start hotter to allow escaping the 565 valley
        T = 500.0  
        alpha = 0.99 
        
        # Track stagnation
        iters_since_improvement = 0
        
        for i in range(lns_iters):
            # Autosave check
            if time.time() - last_save > save_interval:
                self.save_solution_to_disk(best_state)
                last_save = time.time()

            # Save backup of current working solution
            backup = [(r.family.id, [o.id for o in r.orders]) for r in routes]

            # --- DYNAMIC RUIN STRATEGY ---
            # If we haven't improved in 50 iters, go NUCLEAR (Destroy 60%)
            # Otherwise, standard variable ruin (20-40%)
            if iters_since_improvement > 50:
                ruin_fraction = 0.6
                print(f"  [Stagnation detected] Applying NUCLEAR ruin (60%)...")
                iters_since_improvement = 0 # Reset counter after explosion
                # Re-heat temperature to accept the aftermath
                T = max(T, 200.0) 
            else:
                ruin_fraction = random.uniform(0.2, 0.4)

            # Apply Ruin
            removed = []
            if random.random() < 0.5: 
                removed = self.ruin_radial(routes, ruin_fraction)
            else: 
                all_o = [o for r in routes for o in r.orders]
                n_remove = max(1, int(len(all_o) * ruin_fraction))
                removed = random.sample(all_o, n_remove)
                for r in routes: r.orders = [o for o in r.orders if o not in removed]

            routes[:] = [r for r in routes if r.orders]

            # 2. Repair & Optimize
            self.repair_regret(routes, removed)
            self.local_search_VND(routes)

            # 3. Acceptance (Simulated Annealing)
            curr_c = sum(r.calculate_cost() for r in routes)
            delta = curr_c - best_c
            
            accepted = False
            if delta < -0.01: 
                accepted = True
            elif random.random() < math.exp(-delta / T): 
                accepted = True
            
            if accepted:
                if delta < -0.01:
                    best_c = curr_c
                    best_state = [(r.family.id, [o.id for o in r.orders]) for r in routes]
                    iters_since_improvement = 0
                    print(f"  Iter {i}: NEW BEST {best_c:.2f} (T={T:.1f})")
                else:
                    # Accepted worse solution to explore
                    if i % 50 == 0:
                        print(f"  Iter {i}: Exploring... Cost {curr_c:.2f} (Delta {delta:.2f})")
            else:
                # Revert to backup
                routes = []
                for fid, oids in backup:
                    nr = Route(self.families[fid], self.depot_pos)
                    nr.orders = [self.order_map[oid] for oid in oids]
                    routes.append(nr)
                
                iters_since_improvement += 1

            # Cooling
            T = max(0.1, T * alpha)

        # Final Save
        final = []
        for fid, oids in best_state:
            nr = Route(self.families[fid], self.depot_pos)
            nr.orders = [self.order_map[oid] for oid in oids]
            final.append(nr)
            
        print(f"[{self.instance_name}] Final: {best_c:.2f} ({time.time()-start_t:.1f}s)\n")
        self.save_solution_to_disk(best_state, suffix="") # Save final without autosave suffix
        return final

# --- MAIN EXECUTION ---
if __name__ == "__main__":
    # Example usage
    #solver = CalifraisSolver('vehicles.csv', 'instance_01.csv')
    #routes = solver.run_pipeline(warm_start_path='solution_01.csv', lns_iters=5000, save_interval=300)
    #routes = CalifraisSolver.load_solution(solver, 'solution_01.csv')
    #print(sum(r.calculate_cost() for r in routes))
    solver = CalifraisSolver('vehicles.csv', 'instance_01.csv')
    # Run the Grid Search instead of the standard pipeline
    solver.run_fleet_grid_search()