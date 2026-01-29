import pandas as pd
import numpy as np
import random
import os
import glob
import time
import sys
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
        """
        Calculates Total Cost matching the official eval.jl logic.
        Cost = Rental + Fuel + (Diameter * Radius_Factor / 2)
        """
        seq = sequence if sequence is not None else self.orders
        if not seq:
            return 0.0
            
        cost = self.family.rental_cost
        
        # 1. Fuel Cost (Manhattan Distance)
        full_path = [self.depot_pos] + [(o.x, o.y) for o in seq] + [self.depot_pos]
        dist_m = sum(abs(full_path[i+1][0] - full_path[i][0]) + abs(full_path[i+1][1] - full_path[i][1]) 
                     for i in range(len(full_path)-1))
        cost += self.family.fuel_cost * dist_m
        
        # 2. Radius Cost (Linear logic from eval.jl)
        route_diameter = 0.0
        if len(seq) > 1:
            for i in range(len(seq)):
                for j in range(i + 1, len(seq)):
                    # Euclidean distance for diameter
                    d = ((seq[i].x - seq[j].x)**2 + (seq[i].y - seq[j].y)**2)**0.5
                    if d > route_diameter:
                        route_diameter = d
            # Correct official formula: diameter * penalty / 2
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
                        moves = [A + B + C[::-1] + D, A + C + B + D, A + B[::-1] + C + D, A + C[::-1] + B[::-1] + D]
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
        self.instance_name = os.path.basename(instance_path)
        v_df = pd.read_csv(vehicle_path)
        i_df = pd.read_csv(instance_path)
        RHO, to_rad = 6.371e6, np.pi / 180
        depot_row = i_df[i_df['id'] == 0].iloc[0]
        phi_0, lam_0 = depot_row['latitude'], depot_row['longitude']
        self.depot_pos = (0.0, 0.0)
        self.families = {int(r['family']): VehicleFamily(int(r['family']), r['max_capacity'], r['rental_cost'], r['fuel_cost'], r['radius_cost'], r['speed'], r['parking_time'], [r[f'fourier_cos_{n}'] for n in range(4)], [r[f'fourier_sin_{n}'] for n in range(4)]) for _, r in v_df.iterrows()}
        self.orders = [Order(int(r['id']), RHO * np.cos(phi_0 * to_rad) * to_rad * (r['longitude'] - lam_0), RHO * to_rad * (r['latitude'] - phi_0), r['order_weight'], r['window_start'], r['window_end'], r['delivery_duration']) for _, r in i_df.iterrows() if r['id'] != 0]

    def local_search(self, routes: List[Route]):
        improved = True
        while improved:
            improved = False
            routes.sort(key=lambda r: len(r.orders))
            for i, r_src in enumerate(routes):
                for order in list(r_src.orders):
                    for j, r_dst in enumerate(routes):
                        if i == j: continue
                        for pos in range(len(r_dst.orders)+1):
                            test_dst = r_dst.orders[:pos] + [order] + r_dst.orders[pos:]
                            if r_dst.check_feasibility(test_dst):
                                test_src = [o for o in r_src.orders if o.id != order.id]
                                if (r_src.calculate_cost(test_src) + r_dst.calculate_cost(test_dst)) < (r_src.calculate_cost() + r_dst.calculate_cost() - 1e-4):
                                    r_src.orders.remove(order); r_dst.orders.insert(pos, order)
                                    r_src.apply_2opt(); r_dst.apply_2opt()
                                    improved = True; break
                        if improved: break
                    if improved: break
                if improved: break
            routes[:] = [r for r in routes if r.orders]

    def run_pipeline(self, threshold=5000, lns_iters=100):
        start_t = time.time()
        coords = np.array([[o.x, o.y] for o in self.orders])
        Z = linkage(coords, method='ward')
        labels = fcluster(Z, threshold, criterion='distance')
        clusters = {}
        for idx, lbl in enumerate(labels): clusters.setdefault(lbl, []).append(self.orders[idx])
        
        routes = []
        for subset in clusters.values():
            un = sorted(subset, key=lambda o: o.window_start)
            while un:
                seed = un.pop(0)
                # Strategy: Start with Family 3 (largest) to minimize rentals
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
        
        def polish(rs):
            for _ in range(2):
                for r in rs: r.apply_2opt(); r.apply_3opt()
                self.local_search(rs)
                for r in rs:
                    best_f, min_c = r.family, r.calculate_cost()
                    for fam in self.families.values():
                        tr = Route(fam, self.depot_pos); tr.orders = r.orders
                        if tr.check_feasibility(r.orders) and tr.calculate_cost() < min_c:
                            min_c, best_f = tr.calculate_cost(), fam
                    r.family = best_f

        polish(routes)
        best_c = sum(r.calculate_cost() for r in routes)
        best_state = [(r.family.id, [o.id for o in r.orders]) for r in routes]

        for i in range(lns_iters):
            test_rs = []
            for fid, oids in best_state:
                nr = Route(self.families[fid], self.depot_pos)
                nr.orders = [next(o for o in self.orders if o.id == oid) for oid in oids]
                test_rs.append(nr)
            
            # More aggressive ruin since radius penalty is low
            all_o = [o for r in test_rs for o in r.orders]
            removed = random.sample(all_o, max(1, int(len(all_o) * 0.2)))
            for r in test_rs: r.orders = [o for o in r.orders if o not in removed]
            test_rs[:] = [r for r in test_rs if r.orders]
            random.shuffle(removed)
            for o in removed:
                bi, bp, mi = -1, -1, float('inf')
                for idx, r in enumerate(test_rs):
                    for p in range(len(r.orders)+1):
                        test = r.orders[:p]+[o]+r.orders[p:]
                        if r.check_feasibility(test):
                            inc = r.calculate_cost(test)-r.calculate_cost()
                            if inc < mi: mi, bi, bp = inc, idx, p
                cheapest_f = min(self.families.values(), key=lambda f: f.rental_cost)
                if cheapest_f.rental_cost < mi:
                    nr = Route(cheapest_f, self.depot_pos); nr.orders.append(o); test_rs.append(nr)
                elif bi != -1: test_rs[bi].orders.insert(bp, o)
            
            polish(test_rs)
            curr_c = sum(r.calculate_cost() for r in test_rs)
            if curr_c < best_c - 0.01:
                best_c, best_state = curr_c, [(r.family.id, [o.id for o in r.orders]) for r in test_rs]
                if i % 10 == 0: print(f"  Iter {i}: Best {best_c:.2f}")

        final = []
        for fid, oids in best_state:
            nr = Route(self.families[fid], self.depot_pos)
            nr.orders = [next(o for o in self.orders if o.id == oid) for oid in oids]
            final.append(nr)
        print(f"[{self.instance_name}] Final: {best_c:.2f} ({time.time()-start_t:.1f}s)\n")
        return final

def run_batch():
    """Simplified batch execution for the final night run."""
    if not os.path.exists('solutions'): 
        os.makedirs('solutions')
    
    # Find all available instances
    instance_files = sorted(glob.glob('instance_*.csv'))
    if not instance_files:
        print("Error: No instance_XX.csv files found in the current directory.")
        return

    print(f"--- STARTING FINAL BATCH RUN: {len(instance_files)} INSTANCES ---")
    print(f"Settings: Threshold=8000, LNS_Iterations=200\n")
    
    batch_start = time.time()

    for f_path in instance_files:
        # Extract instance number (e.g., '01' from 'instance_01.csv')
        inst_num = os.path.basename(f_path).split('_')[-1].split('.')[0]
        
        # Initialize Solver
        solver = CalifraisSolver('vehicles.csv', f_path)
        
        # Run Pipeline with high iterations for maximum quality
        routes = solver.run_pipeline(threshold=8000, lns_iters=200)
        
        # Prepare Export Data
        max_len = max(len(r.orders) for r in routes) if routes else 0
        rows = []
        for r in routes:
            # Create row: family_id followed by order_ids
            row = [r.family.id] + [o.id for o in r.orders] + [''] * (max_len - len(r.orders))
            rows.append(row)
            
        # Save to CSV
        cols = ['family'] + [f'order_{i+1}' for i in range(max_len)]
        output_path = f'solutions/solution_{inst_num}.csv'
        pd.DataFrame(rows, columns=cols).to_csv(output_path, index=False)
        
        elapsed = (time.time() - batch_start) / 60
        print(f"Saved {output_path} (Elapsed: {elapsed:.2f} min)")

    total_duration = (time.time() - batch_start) / 60
    print(f"\n--- BATCH COMPLETE ---")
    print(f"Total Duration: {total_duration:.2f} minutes.")

def threshold_calib():
    if not os.path.exists('solutions'): os.makedirs('solutions')
    
    # We will use Instance 01 as our "tuning" benchmark
    tuning_file = 'instance_01.csv'
    if not os.path.exists(tuning_file):
        print("Tuning file instance_01.csv not found!")
        return

    print("--- STARTING THRESHOLD TUNING ON INSTANCE 01 ---")
    thresholds = [1000, 2000, 4000, 6000, 8000, 10000]
    results = {}

    for t in thresholds:
        print(f"Testing Threshold: {t}...")
        solver = CalifraisSolver('vehicles.csv', tuning_file)
        # Use fewer iterations for tuning to save time
        routes = solver.run_pipeline(threshold=t, lns_iters=40)
        total_c = sum(r.calculate_cost() for r in routes)
        results[t] = total_c
        print(f"  Result for T={t}: {total_c:.2f}€")

    best_t = min(results, key=results.get)
    print(f"\n--- TUNING COMPLETE ---")
    print(f"Best Threshold found: {best_t} (Cost: {results[best_t]:.2f}€)")
    

if __name__ == "__main__":
    sys.stdout = DualLogger("execution_log.txt")
    sys.stderr = sys.stdout 
    random.seed(42)
    threshold_calib()
    run_batch()