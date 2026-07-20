import tkinter as tk
from tkinter import ttk
import random, math, heapq, itertools
from collections import deque

from mesa import Agent, Model
from mesa.time import RandomActivation
from mesa.space import MultiGrid

GRID_W = 30
GRID_H = 30
CELL_PX = 20
CITY_BLOCK_SIZE = 6
TRUCK_CAPACITY = 50
TRUCKS_PER_CITY = 1
ANIMATION_DELAY = 150
BLINK_DELAY = 300

def euclidean(a, b):
    return math.hypot(a[0] - b[0], a[1] - b[1])

def a_star(start, goal, model, grid_w=GRID_W, grid_h=GRID_H):
    if start == goal:
        return [start]
    openh = []
    heapq.heappush(openh, (euclidean(start, goal), 0, start))
    came = {}
    gscore = {start: 0}
    closed = set()
    while openh:
        f, g, cur = heapq.heappop(openh)
        if cur == goal:
            path = [cur]
            while cur in came:
                cur = came[cur]
                path.append(cur)
            return list(reversed(path))
        if cur in closed:
            continue
        closed.add(cur)
        x, y = cur
        for dx, dy in ((1,0),(-1,0),(0,1),(0,-1)):
            nx, ny = x + dx, y + dy
            if 0 <= nx < grid_w and 0 <= ny < grid_h and (nx, ny) not in getattr(model, "obstacles", set()):
                tentative = g + 1
                if (nx,ny) not in gscore or tentative < gscore[(nx,ny)]:
                    came[(nx,ny)] = cur
                    gscore[(nx,ny)] = tentative
                    heapq.heappush(openh, (tentative + euclidean((nx,ny), goal), tentative, (nx,ny)))
    return []

def tsp_bruteforce(points, start):
    if not points:
        return []
    best = None
    best_cost = float('inf')
    for perm in itertools.permutations(points):
        cost = 0
        cur = start
        for p in perm:
            cost += euclidean(cur, p)
            cur = p
        if cost < best_cost:
            best_cost = cost
            best = perm
    return list(best)

def tsp_greedy(points, start):
    pts = list(points)
    cur = start
    order = []
    while pts:
        pts.sort(key=lambda p: euclidean(cur, p))
        nxt = pts.pop(0)
        order.append(nxt)
        cur = nxt
    return order

def solve_tsp(points, start, cutoff=8):
    if len(points) <= cutoff:
        return tsp_bruteforce(points, start)
    return tsp_greedy(points, start)

class Hospital(Agent):
    def __init__(self, unique_id, model, pos, demand, urgency, city_id):
        super().__init__(unique_id, model)
        self.pos = pos
        self.demand = demand
        self.received = 0
        self.urgency = urgency
        self.city_id = city_id
        self.is_emergency = False

    def remaining(self):
        return max(0, self.demand - self.received)

    def step(self):
        pass

class SupplyCenter(Agent):
    def __init__(self, unique_id, model, pos, stock, city_id=None, is_global=False):
        super().__init__(unique_id, model)
        self.pos = pos
        self.stock = stock
        self.city_id = city_id
        self.is_global = is_global

    def step(self):
        pass

class PathMarker(Agent):
    def __init__(self, unique_id, model, color):
        super().__init__(unique_id, model)
        self.color = color
    def step(self):
        pass

class Truck(Agent):
    truck_counter = 1

    def __init__(self, unique_id, model, pos, home_center, capacity=TRUCK_CAPACITY):
        super().__init__(unique_id, model)
        self.pos = pos
        self.home_center = home_center
        self.capacity = capacity

        self.truck_number = Truck.truck_counter
        Truck.truck_counter += 1

        take = min(capacity, home_center.stock)
        self.load = take
        home_center.stock -= take

        self.plan = deque()
        self.waypoints = []
        self.pending_target = None
        self.returning_to_global = False

        self.travel_history = []
        self.color = random.choice(["#d62728", "#1f77b4", "#2ca02c", "#9467bd", "#8c564b", "#e377c2"])
        self.last_tsp_order = []
        self.route_log = []

    def plan_trip(self):
        M = self.model
        if self.home_center.stock <= 0 and self.load <= 0:
            if M.global_center:
                path = a_star(self.pos, M.global_center.pos, model=M)
                if path:
                    self.plan = deque(path[1:])
                    self.returning_to_global = True
                    return True
        if self.pending_target and self.load > 0:
            for h in M.hospitals:
                if h.pos == self.pending_target and h.remaining() > 0:
                    path = a_star(self.pos, h.pos, model=M)
                    if path:
                        self.plan = deque(path[1:])
                        self.waypoints = [h.pos]
                        return True
            self.pending_target = None

        hospitals = [h for h in M.hospitals
                     if h.city_id == self.home_center.city_id and h.remaining() > 0]

        emergencies = [h for h in hospitals if h.is_emergency]
        if emergencies:
            emergencies.sort(key=lambda h: euclidean(self.pos, h.pos))
            target = emergencies[0]
            path = a_star(self.pos, target.pos, model=M)
            if path:
                self.plan = deque(path[1:])
                self.waypoints = [target.pos]
                self.returning_to_global = False
                return True

        if not hospitals:
            if self.load <= 0 and self.home_center.stock <= 0 and M.global_center:
                path = a_star(self.pos, M.global_center.pos, model=M)
                if path:
                    self.plan = deque(path[1:])
                    self.returning_to_global = True
                    return True
            return False

        demand_list = [(h, h.remaining()) for h in hospitals]
        demand_list.sort(key=lambda x: (-x[0].urgency, x[1]))

        targets = []
        load_left = self.load

        for h, rem in demand_list:
            if load_left <= 0:
                break
            give = min(load_left, rem)
            if give > 0:
                targets.append(h.pos)
                load_left -= give

        if not targets:
            return False

        tsp_order = solve_tsp(targets, self.pos, cutoff=7)
        self.last_tsp_order = tsp_order[:]

        fullpath = []
        cur = self.pos
        for wp in tsp_order:
            sub = a_star(cur, wp, model=M)
            if sub:
                if fullpath and sub[0] == fullpath[-1]:
                    fullpath.extend(sub[1:])
                else:
                    fullpath.extend(sub)
                cur = wp

        if self.home_center.stock > 0:
            ret = a_star(cur, self.home_center.pos, model=M)
            if ret:
                fullpath.extend(ret[1:])
            self.returning_to_global = False
        else:
            if M.global_center:
                ret = a_star(cur, M.global_center.pos, model=M)
                if ret:
                    fullpath.extend(ret[1:])
                self.returning_to_global = True

        if fullpath and fullpath[0] == self.pos:
            fullpath = fullpath[1:]

        self.plan = deque(fullpath)
        self.waypoints = tsp_order
        return True

    def step(self):
        M = self.model

        if not self.plan:
            if self.load <= 0 and self.home_center.stock > 0:
                take = min(self.capacity, self.home_center.stock)
                self.load += take
                self.home_center.stock -= take

            planned = self.plan_trip()
            if not planned:
                return

        if self.plan:
            next_pos = self.plan.popleft()
            try:
                M.grid.move_agent(self, next_pos)
            except:
                M.grid.place_agent(self, next_pos)

            self.pos = next_pos
            self.travel_history.append(self.pos)

            for a in M.grid.get_cell_list_contents([self.pos]):
                if isinstance(a, Hospital) and self.load > 0:
                    before = self.load
                    give = min(a.remaining(), self.load)
                    a.received += give
                    self.load -= give

                    self.route_log.append(f"{self.pos[0]},{self.pos[1]} ({before}->{self.load})")

                    if a.is_emergency and a.remaining() == 0:
                        a.is_emergency = False
                        a.urgency = random.randint(1, 10)

                    if a.remaining() > 0 and self.load == 0:
                        self.pending_target = a.pos
                        back_path = a_star(self.pos, self.home_center.pos, model=M)
                        if back_path:
                            self.plan = deque(back_path[1:])
                            self.waypoints = []
                            return

        if self.pos == self.home_center.pos or (M.global_center and self.pos == M.global_center.pos):

            center = self.home_center if self.pos == self.home_center.pos else M.global_center

            if self.load < self.capacity and center.stock > 0:
                take = min(self.capacity - self.load, center.stock)
                self.load += take
                center.stock -= take

        if self.pos == self.home_center.pos:
            if self.route_log:
                route_str = " → ".join(self.route_log)
                print(f"Truck {self.truck_number} route: {route_str} → complete")
                self.route_log = []

            if self.travel_history:
                for p in self.travel_history:
                    pm = PathMarker(M.next_id(), M, self.color)
                    M.grid.place_agent(pm, p)
                    M.path_markers.append(pm)
                self.travel_history = []

            self.pending_target = None


class MedicalModel(Model):
    def __init__(self, num_cities=3, hospitals_per_city=4, global_stock=2000, local_stock_list=None):
        super().__init__()
        self.num_cities = max(1, min(8, int(num_cities)))
        self.hospitals_per_city = int(hospitals_per_city)
        self.grid = MultiGrid(GRID_W, GRID_H, torus=False)
        self.schedule = RandomActivation(self)

        self.cities = []
        self.hospitals = []
        self.local_centers = []
        self.trucks = []
        self.global_center = None
        self.path_markers = []

        if local_stock_list is None:
            local_stock_list = [150] * self.num_cities

        palette = ["#f7a35c","#7cb5ec","#90ed7d","#f15c80","#e4d354","#8085e9","#c7b42c","#7bd3b6"]

        placed = set()
        city_centers = []
        for cid in range(self.num_cities):
            placed_ok = False
            for attempt in range(200):
                x0 = random.randint(0, GRID_W - CITY_BLOCK_SIZE)
                y0 = random.randint(0, GRID_H - CITY_BLOCK_SIZE)
                cells = [(x0+dx, y0+dy) for dx in range(CITY_BLOCK_SIZE) for dy in range(CITY_BLOCK_SIZE)]
                if any(c in placed for c in cells):
                    continue
                for c in cells:
                    placed.add(c)
                city_centers.append((cid, cells, palette[cid % len(palette)]))
                placed_ok = True
                break
            if not placed_ok:
                for attempt in range(500):
                    x = random.randrange(GRID_W)
                    y = random.randrange(GRID_H)
                    if (x,y) not in placed:
                        placed.add((x,y))
                        city_centers.append((cid, [(x,y)], palette[cid % len(palette)]))
                        break

        for cid, cells, color in city_centers:
            self.cities.append((cid, cells, color))


        self.obstacles = set()
        OBSTACLE_DENSITY = 0.18

        for x in range(GRID_W):
            for y in range(GRID_H):
                if random.random() < OBSTACLE_DENSITY:
                    self.obstacles.add((x, y))

        cx, cy = GRID_W//2, GRID_H//2
        center_radius = 2
        for dx in range(-center_radius, center_radius+1):
            for dy in range(-center_radius, center_radius+1):
                p = (cx+dx, cy+dy)
                if 0 <= p[0] < GRID_W and 0 <= p[1] < GRID_H and p in self.obstacles:
                    self.obstacles.remove(p)

       
        gc_pos = (cx, cy)
        if gc_pos in self.obstacles:
            found = False
            for d in range(max(GRID_W, GRID_H)):
                for dx in range(-d, d+1):
                    for dy in range(-d, d+1):
                        x = gc_pos[0] + dx
                        y = gc_pos[1] + dy
                        if 0 <= x < GRID_W and 0 <= y < GRID_H and (x,y) not in self.obstacles:
                            gc_pos = (x,y)
                            found = True
                            break
                    if found:
                        break
                if found:
                    break

        self.global_center = SupplyCenter(self.next_id(), self, gc_pos, stock=max(0, int(global_stock)), city_id=None, is_global=True)
        self.grid.place_agent(self.global_center, gc_pos)
        self.schedule.add(self.global_center)

       
        for cid, cells, color in self.cities:

            free_cells = [c for c in cells if c not in self.obstacles]
            if not free_cells:
                sc_pos = random.choice(cells)
                if sc_pos in self.obstacles:
                    self.obstacles.discard(sc_pos)
            else:
                sc_pos = random.choice(free_cells)

            stock = local_stock_list[cid] if cid < len(local_stock_list) else 150
            sc = SupplyCenter(self.next_id(), self, sc_pos, stock=stock, city_id=cid, is_global=False)
            self.local_centers.append(sc)
            self.grid.place_agent(sc, sc_pos)
            self.schedule.add(sc)

            for _ in range(self.hospitals_per_city):
                free_h_cells = [c for c in cells if c not in self.obstacles]
                if free_h_cells:
                    pos = random.choice(free_h_cells)
                else:
                    pos = random.choice(cells)
                    if pos in self.obstacles:
                        self.obstacles.discard(pos)

                demand = random.randint(20, 80)
                urgency = random.randint(1, 10)
                h = Hospital(self.next_id(), self, pos, demand=demand, urgency=urgency, city_id=cid)
                self.hospitals.append(h)
                self.grid.place_agent(h, pos)
                self.schedule.add(h)

            for _ in range(TRUCKS_PER_CITY):
                t = Truck(self.next_id(), self, sc_pos, home_center=sc, capacity=TRUCK_CAPACITY)
                self.trucks.append(t)
                self.grid.place_agent(t, sc_pos)
                self.schedule.add(t)

        agent_positions = set([sc.pos for sc in self.local_centers] +
                              [h.pos for h in self.hospitals] +
                              [self.global_center.pos])

        for p in agent_positions:
            if p in self.obstacles:
                self.obstacles.discard(p)


        # EMERGENCIES
        FIXED_EMERGENCY_COUNT = 2
        sorted_hospitals = sorted(self.hospitals, key=lambda h: h.urgency, reverse=True)
        for h in sorted_hospitals[:FIXED_EMERGENCY_COUNT]:
            h.is_emergency = True
            h.urgency = 999

    def step(self):
        self.schedule.step()




class App:
    def __init__(self, root):
        self.root = root
        root.title("Medical Supply (Mesa + Tkinter) — Final (with Obstacles)")

        self.model = None
        self.running = False
        self._job = None
        self.blink_state = True

        self.control_frame = ttk.Frame(root, padding=8)
        self.control_frame.grid(row=0, column=0, sticky="ns")

        canvas_width = GRID_W * CELL_PX
        canvas_height = GRID_H * CELL_PX
        self.canvas = tk.Canvas(root, width=canvas_width, height=canvas_height, bg="white")
        self.canvas.grid(row=0, column=1, padx=6, pady=6)
        self.canvas.bind("<Button-1>", self.on_canvas_click)

        self.num_cities_var = tk.IntVar(value=3)
        self.hosp_per_city_var = tk.IntVar(value=4)
        self.global_stock_var = tk.IntVar(value=2000)

        ttk.Label(self.control_frame, text="Number of Cities:").grid(row=0, column=0, sticky="w")
        self.num_cities_entry = ttk.Entry(self.control_frame, textvariable=self.num_cities_var, width=8)
        self.num_cities_entry.grid(row=0, column=1, pady=2)

        ttk.Label(self.control_frame, text="Hospitals per City:").grid(row=1, column=0, sticky="w")
        self.hospitals_entry = ttk.Entry(self.control_frame, textvariable=self.hosp_per_city_var, width=8)
        self.hospitals_entry.grid(row=1, column=1, pady=2)

        ttk.Label(self.control_frame, text="Global Stock:").grid(row=2, column=0, sticky="w")
        self.global_stock_entry = ttk.Entry(self.control_frame, textvariable=self.global_stock_var, width=8)
        self.global_stock_entry.grid(row=2, column=1, pady=2)

        self.make_stocks_btn = ttk.Button(self.control_frame, text="Generate City Stock Inputs", command=self.generate_city_stock_inputs)
        self.make_stocks_btn.grid(row=3, column=0, columnspan=2, pady=(6,4))

        ttk.Label(self.control_frame, text="Local Stock per City:").grid(row=4, column=0, columnspan=2, sticky="w")

        self.city_stock_frame = ttk.Frame(self.control_frame)
        self.city_stock_frame.grid(row=5, column=0, columnspan=2, sticky="w")
        self.city_stock_entries = []

        self.generate_world_btn = ttk.Button(self.control_frame, text="Generate World", command=self.generate_world)
        self.generate_world_btn.grid(row=6, column=0, columnspan=2, pady=(8,4))

        self.start_btn = ttk.Button(self.control_frame, text="Start Simulation", command=self.start_simulation, state="disabled")
        self.start_btn.grid(row=7, column=0, columnspan=2, pady=4)

        self.reset_btn = ttk.Button(self.control_frame, text="Reset", command=self.reset_world)
        self.reset_btn.grid(row=8, column=0, columnspan=2, pady=4)

        self.info_label = ttk.Label(self.control_frame, text="Status: Ready", wraplength=180)
        self.info_label.grid(row=9, column=0, columnspan=2, pady=(8,0))

        self.draw_grid_lines()
        self.root.after(BLINK_DELAY, self.blink_emergency)



    def draw_grid_lines(self):
        self.canvas.delete("all")
        for x in range(GRID_W):
            for y in range(GRID_H):
                x1, y1 = x * CELL_PX, y * CELL_PX
                x2, y2 = x1 + CELL_PX, y1 + CELL_PX
                self.canvas.create_rectangle(x1, y1, x2, y2, fill="white", outline="#dddddd")

    def generate_city_stock_inputs(self):
        try:
            num = int(self.num_cities_entry.get())
        except Exception:
            self.info_label.config(text="Status: Invalid number of cities")
            return
        num = max(1, min(8, num))
        for w in self.city_stock_frame.winfo_children():
            w.destroy()
        self.city_stock_entries.clear()
        for i in range(num):
            lbl = ttk.Label(self.city_stock_frame, text=f"City {i} stock:")
            lbl.grid(row=i, column=0, sticky="w", pady=1)
            var = tk.IntVar(value=150)
            ent = ttk.Entry(self.city_stock_frame, width=8, textvariable=var)
            ent.grid(row=i, column=1, sticky="w", pady=1)
            self.city_stock_entries.append((var, ent))
        self.info_label.config(text=f"Status: {num} city stock inputs created")

    def generate_world(self):
        if self._job:
            self.root.after_cancel(self._job)
            self._job = None
        try:
            num_cities = int(self.num_cities_entry.get())
            hospitals_per_city = int(self.hospitals_entry.get())
            global_stock = int(self.global_stock_entry.get())
        except Exception:
            self.info_label.config(text="Status: Invalid entries")
            return
        local_stocks = []
        if self.city_stock_entries:
            for var, ent in self.city_stock_entries:
                try:
                    local_stocks.append(int(var.get()))
                except Exception:
                    local_stocks.append(150)
        else:
            for _ in range(num_cities):
                local_stocks.append(150)

        self.model = MedicalModel(num_cities=num_cities, hospitals_per_city=hospitals_per_city, global_stock=global_stock, local_stock_list=local_stocks)
        self.draw_all()
        self.info_label.config(text=f"Status: World generated ({len(self.model.cities)} cities, {len(self.model.hospitals)} hospitals)")
        self.start_btn.config(state="normal")

    def draw_all(self):
        self.draw_grid_lines()
        if self.model is None:
            return

        for (x, y) in self.model.obstacles:
            x1, y1 = x*CELL_PX, y*CELL_PX
            x2, y2 = x1 + CELL_PX, y1 + CELL_PX
            self.canvas.create_rectangle(x1, y1, x2, y2, fill="#555555", outline="#333333")

        for cid, cells, color in self.model.cities:
            for (x,y) in cells:
                x1,y1 = x*CELL_PX, y*CELL_PX
                x2,y2 = x1+CELL_PX, y1+CELL_PX
                self.canvas.create_rectangle(x1,y1,x2,y2, fill=color, outline="#bbbbbb")

        for pm in list(self.model.path_markers):
            x,y = pm.pos
            x1,y1 = x*CELL_PX + CELL_PX*0.25, y*CELL_PX + CELL_PX*0.25
            x2,y2 = x1 + CELL_PX*0.5, y1 + CELL_PX*0.5
            self.canvas.create_rectangle(x1,y1,x2,y2, fill=pm.color, outline="")

        if self.model.global_center:
            gx,gy = self.model.global_center.pos
            x1,y1 = gx*CELL_PX, gy*CELL_PX
            x2,y2 = x1+CELL_PX, y1+CELL_PX
            self.canvas.create_rectangle(x1,y1,x2,y2, fill="#1f77b4", outline="black")
            self.canvas.create_text(x1+CELL_PX/2, y1+CELL_PX/2, text=f"GC\n{self.model.global_center.stock}", fill="white", font=("TkDefaultFont",8))

        for sc in self.model.local_centers:
            x,y = sc.pos
            x1,y1 = x*CELL_PX, y*CELL_PX
            x2,y2 = x1+CELL_PX, y1+CELL_PX
            self.canvas.create_rectangle(x1,y1,x2,y2, fill="#2ca02c", outline="black")
            self.canvas.create_text(x*CELL_PX + CELL_PX/2, y*CELL_PX + CELL_PX/2, text=str(sc.stock), fill="white", font=("TkDefaultFont",8))

        for h in self.model.hospitals:
            x,y = h.pos
            x1,y1 = x*CELL_PX + 4, y*CELL_PX + 4
            x2,y2 = x1 + CELL_PX - 8, y1 + CELL_PX - 8
            if h.is_emergency:
                fill = "black" if self.blink_state else "red"
                outline = "yellow"
                width = 3
            else:
                u = max(1, min(10, h.urgency))
                red = int(120 + (u-1)*(135/9))
                fill = f"#{red:02x}3333"
                outline = "black"
                width = 1
            self.canvas.create_oval(x1,y1,x2,y2, fill=fill, outline=outline, width=width)
            self.canvas.create_text(x*CELL_PX + CELL_PX/2, y*CELL_PX + CELL_PX/2, text=f"{h.received}/{h.demand}", fill="white", font=("TkDefaultFont",8))

        for t in self.model.trucks:
            x,y = t.pos
            x1,y1 = x*CELL_PX + 6, y*CELL_PX + 6
            x2,y2 = x1 + CELL_PX - 12, y1 + CELL_PX - 12
            color = t.color if t.load > 0 else "#ff7f0e"
            self.canvas.create_rectangle(x1,y1,x2,y2, fill=color, outline="black")
            self.canvas.create_text(x*CELL_PX + CELL_PX/2, y*CELL_PX + CELL_PX/2, text=str(t.load), fill="white", font=("TkDefaultFont",8))

    def start_simulation(self):
        if not self.model:
            self.info_label.config(text="Status: Generate world first")
            return
        self.running = True
        self.start_btn.config(state="disabled")
        self.generate_world_btn.config(state="disabled")
        self.make_stocks_btn.config(state="disabled")
        self.num_cities_entry.config(state="disabled")
        self.hospitals_entry.config(state="disabled")
        self.global_stock_entry.config(state="disabled")
        for var, ent in self.city_stock_entries:
            ent.config(state="disabled")
        self.info_label.config(text="Status: Simulation running")
        self.schedule_step()

    def schedule_step(self):
        if not self.running or self.model is None:
            return
        self.model.step()
        self.draw_all()

        rem_demand = sum(h.remaining() for h in self.model.hospitals)
        rem_local_stock = sum(sc.stock for sc in self.model.local_centers)
        rem_global = self.model.global_center.stock if self.model.global_center else 0

        if rem_demand <= 0 or (rem_local_stock <= 0 and rem_global <= 0):
            self.info_label.config(text="Status: Finished — Delivered all or no stock left")
            self.running = False
            self.generate_world_btn.config(state="normal")
            self.make_stocks_btn.config(state="normal")
            self.num_cities_entry.config(state="normal")
            self.hospitals_entry.config(state="normal")
            self.global_stock_entry.config(state="normal")
            for var, ent in self.city_stock_entries:
                ent.config(state="normal")
            self.start_btn.config(state="disabled")
            return

        self._job = self.root.after(ANIMATION_DELAY, self.schedule_step)

    def reset_world(self):
        if self._job:
            self.root.after_cancel(self._job)
            self._job = None
        self.running = False
        self.model = None
        self.draw_grid_lines()
        self.info_label.config(text="Status: Reset. Enter params and generate world.")
        self.start_btn.config(state="disabled")
        self.generate_world_btn.config(state="normal")
        self.make_stocks_btn.config(state="normal")
        self.num_cities_entry.config(state="normal")
        self.hospitals_entry.config(state="normal")
        self.global_stock_entry.config(state="normal")
        for var, ent in self.city_stock_entries:
            ent.config(state="normal")

    def on_canvas_click(self, event):
        if not self.model:
            return
        gx = event.x // CELL_PX
        gy = event.y // CELL_PX
        for a in self.model.grid.get_cell_list_contents([(gx, gy)]):
            if isinstance(a, Hospital):
                a.is_emergency = not a.is_emergency
                if a.is_emergency:
                    a.urgency = 999
                else:
                    a.urgency = random.randint(1, 10)
                self.draw_all()
                return

    def blink_emergency(self):
        self.blink_state = not self.blink_state
        if self.model:
            self.draw_all()
        self.root.after(BLINK_DELAY, self.blink_emergency)


if __name__ == "__main__":
    root = tk.Tk()
    app = App(root)
    root.mainloop()
