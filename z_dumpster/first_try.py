import pandas as pd
import numpy as np
import random
import time
from dataclasses import dataclass
from typing import List, Dict, Tuple
from scipy.cluster.hierarchy import linkage, fcluster

# --- DATA CLASSES ---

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
        curr_time, curr_x, curr_y = 0.0, self.depot_pos[0], self.depot_pos[1]
        omega = 2 * np.pi / 86400
        for order in sequence:
            dist = abs(order.x - curr_x) + abs(order.y - curr_y)
            tau_ref = (dist / self.family.speed) + self.family.parking_time
            gamma = sum(self.family.fourier_cos[n] * np.cos(n * omega * curr_time) + 
                        self.family.fourier_sin[n] * np.sin(n * omega * curr_time) for n in range(4))
            arr_time = curr_time + tau_ref * gamma
            if arr_time > order.window_end: return False
            curr_time = max(arr_time, order.window_start) + order.duration
            curr_x, curr_y = order.x, order.y
        return True

    def calculate_cost(self, sequence: List[Order] | None = None) -> float:
        seq = sequence if sequence is not None else self.orders
        if not seq: return 0.0
        cost = self.family.rental_cost
        full_path = [self.depot_pos] + [(o.x, o.y) for o in seq] + [self.depot_pos]
        dist_m = sum(abs(full_path[i+1][0] - full_path[i][0]) + abs(full_path[i+1][1] - full_path[i][1]) for i in range(len(full_path)-1))
        cost += self.family.fuel_cost * dist_m
        if len(seq) > 1:
            max_sq_dist = max(((seq[i].x - seq[j].x)**2 + (seq[i].y - seq[j].y)**2 for i in range(len(seq)) for j in range(i+1, len(seq))), default=0.0)
            cost += self.family.radius_cost * (0.25 * max_sq_dist)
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
            if n < 3: return
            for i in range(n - 2):
                for j in range(i + 1, n - 1):
                    for k in range(j + 1, n):
                        A, B, C, D = self.orders[:i+1], self.orders[i+1:j+1], self.orders[j+1:k+1], self.orders[k+1:]
                        for new_seq in [A+B[::-1]+C[::-1]+D, A+C+B+D, A+C[::-1]+B+D, A+B+C[::-1]+D, A+C+B[::-1]+D]:
                            if self.check_feasibility(new_seq):
                                new_c = self.calculate_cost(new_seq)
                                if new_c < best_c - 1e-4:
                                    self.orders, best_c, improved = new_seq, new_c, True
                                    break
                        if improved: break
                    if improved: break
                if improved: break

class CalifraisSolver:
    def __init__(self, v_path, i_path):
        v_df, i_df = pd.read_csv(v_path), pd.read_csv(i_path)
        RHO, to_rad = 6.371e6, np.pi / 180
        depot_row = i_df[i_df['id'] == 0].iloc[0]
        self.depot_pos = (0.0, 0.0)
        phi_0, lam_0 = depot_row['latitude'], depot_row['longitude']
        self.families = {int(r['family']): VehicleFamily(int(r['family']), r['max_capacity'], r['rental_cost'], r['fuel_cost'], r['radius_cost'], r['speed'], r['parking_time'], [r[f'fourier_cos_{n}'] for n in range(4)], [r[f'fourier_sin_{n}'] for n in range(4)]) for _, r in v_df.iterrows()}
        self.orders = [Order(int(r['id']), RHO * np.cos(phi_0 * to_rad) * to_rad * (r['longitude'] - lam_0), RHO * to_rad * (r['latitude'] - phi_0), r['order_weight'], r['window_start'], r['window_end'], r['delivery_duration']) for _, r in i_df.iterrows() if r['id'] != 0]

    def relocate_orders(self, routes: List[Route]):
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

    def exchange_orders(self, routes: List[Route]):
        improved = True
        while improved:
            improved = False
            for i in range(len(routes)):
                for j in range(i + 1, len(routes)):
                    r1, r2 = routes[i], routes[j]
                    for idx1, o1 in enumerate(r1.orders):
                        for idx2, o2 in enumerate(r2.orders):
                            t1, t2 = r1.orders[:idx1]+[o2]+r1.orders[idx1+1:], r2.orders[:idx2]+[o1]+r2.orders[idx2+1:]
                            if r1.check_feasibility(t1) and r2.check_feasibility(t2):
                                if (r1.calculate_cost(t1) + r2.calculate_cost(t2)) < (r1.calculate_cost() + r2.calculate_cost() - 1e-4):
                                    r1.orders, r2.orders = t1, t2
                                    r1.apply_2opt(); r2.apply_2opt()
                                    improved = True; break
                        if improved: break
                    if improved: break

    def ruin_and_recreate(self, routes: List[Route], ruin_fraction=0.15, temp=0.0):
        all_o = [o for r in routes for o in r.orders]
        num = max(1, int(len(all_o) * ruin_fraction))
        removed = random.sample(all_o, num)
        for r in routes: r.orders = [o for o in r.orders if o not in removed]
        routes[:] = [r for r in routes if r.orders]
        random.shuffle(removed)
        for o in removed:
            best_r_idx, best_p, min_inc = -1, -1, float('inf')
            for i, r in enumerate(routes):
                for p in range(len(r.orders)+1):
                    test = r.orders[:p]+[o]+r.orders[p:]
                    if r.check_feasibility(test):
                        inc = r.calculate_cost(test) - r.calculate_cost()
                        if inc < min_inc: min_inc, best_r_idx, best_p = inc, i, p
            cheapest_new_f = min(self.families.values(), key=lambda f: f.rental_cost)
            if cheapest_new_f.rental_cost < min_inc:
                new_r = Route(cheapest_new_f, self.depot_pos); new_r.orders.append(o); routes.append(new_r)
            elif best_r_idx != -1: routes[best_r_idx].orders.insert(best_p, o)

    def solve_full(self, threshold=1000, lns_iters=10, ruin_fraction=0.2):
        # 1. Clustering + Greedy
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
                curr = Route(self.families[1], self.depot_pos); curr.orders.append(seed)
                while True:
                    best_ins, min_inc = None, float('inf')
                    for o in un:
                        for p in range(len(curr.orders)+1):
                            test = curr.orders[:p]+[o]+curr.orders[p:]
                            if curr.check_feasibility(test):
                                inc = curr.calculate_cost(test) - curr.calculate_cost()
                                if inc < min_inc: min_inc, best_ins = inc, (o, p)
                    if best_ins: o, p = best_ins; curr.orders.insert(p, o); un.remove(o)
                    else: break
                curr.apply_2opt(); routes.append(curr)

        def ls(rs):
            for _ in range(2): # Double pass for tighter convergence
                for r in rs: r.apply_2opt(); r.apply_3opt()
                self.relocate_orders(rs); self.exchange_orders(rs)
            for r in rs:
                best_f, min_c = r.family, r.calculate_cost()
                for fam in self.families.values():
                    tr = Route(fam, self.depot_pos); tr.orders = r.orders
                    if tr.check_feasibility(r.orders):
                        c = tr.calculate_cost();
                        if c < min_c: min_c, best_f = c, fam
                r.family = best_f

        ls(routes)
        best_c = sum(r.calculate_cost() for r in routes)
        best_state = [(r.family.id, [o.id for o in r.orders]) for r in routes]

        # LNS with Simulated Annealing-lite
        for i in range(lns_iters):
            test_rs = []
            for fid, oids in best_state:
                nr = Route(self.families[fid], self.depot_pos)
                nr.orders = [next(o for o in self.orders if o.id == oid) for oid in oids]
                test_rs.append(nr)
            
            # Dynamic ruin: more aggressive if stuck
            curr_ruin = ruin_fraction if i % 5 != 0 else min(0.4, ruin_fraction * 1.5)
            self.ruin_and_recreate(test_rs, ruin_fraction=curr_ruin)
            ls(test_rs)
            
            curr_c = sum(r.calculate_cost() for r in test_rs)
            if curr_c < best_c:
                best_c, best_state = curr_c, [(r.family.id, [o.id for o in r.orders]) for r in test_rs]
                print(f"Iteration {i}: Improved to {best_c:.2f}€")

        final = []
        for fid, oids in best_state:
            nr = Route(self.families[fid], self.depot_pos)
            nr.orders = [next(o for o in self.orders if o.id == oid) for oid in oids]
            final.append(nr)
        return final

# --- USAGE EXAMPLES ---
if __name__ == "__main__":
    # Example 1: Run Instance 01 with a tuned threshold and LNS
    print("Running optimization for Instance 01...")
    solver_01 = CalifraisSolver('vehicles.csv', 'instance_01.csv')
    # threshold 1000 often gives a good spatial starting point for small instances
    routes_01 = solver_01.solve_full(threshold=1000, lns_iters=10)
    
    # Export solution
    max_o = max(len(r.orders) for r in routes_01)
    rows = [[r.family.id] + [o.id for o in r.orders] + ['']*(max_o-len(r.orders)) for r in routes_01]
    pd.DataFrame(rows, columns=['family']+[f'order_{i+1}' for i in range(max_o)]).to_csv('solution_01.csv', index=False)
    print(f"Solution 01 saved. Final Cost: {sum(r.calculate_cost() for r in routes_01):.2f}€")
    
    # Example 2: Run Instance 02 (if file exists locally)
    # try:
    #     solver_02 = CalifraisSolver('vehicles.csv', 'instance_02.csv')
    #     routes_02 = solver_02.solve_full(threshold=2000, lns_iters=20) # More iters for larger instance
    #     # ... save solution ...
    # except FileNotFoundError:
    #     print("\ninstance_02.csv not found, skipping Example 2.")