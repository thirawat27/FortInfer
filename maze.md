```python
import random
import heapq

# ขนาดของเขาวงกต
WIDTH, HEIGHT = 21, 41

# ฟังก์ชันสร้างเขาวงกตแบบสุ่มด้วย recursive backtracking
def generate_maze():
    maze = [[1 for _ in range(WIDTH)] for _ in range(HEIGHT)]  # สร้างเขาวงกตเต็มด้วยกำแพง
    stack = [(1, 1)]  # เริ่มจากมุมซ้ายบน
    maze[1][1] = 0  # เปิดทางออก
    directions = [(0, 2), (2, 0), (0, -2), (-2, 0)]  # ทิศทางที่เป็นไปได้: ขวา, ลง, ซ้าย, ขึ้น

    while stack:
        x, y = stack[-1]
        neighbors = []
        for dx, dy in directions:
            nx, ny = x + dx, y + dy
            if 0 <= nx < WIDTH and 0 <= ny < HEIGHT and maze[ny][nx] == 1:
                neighbors.append((nx, ny))
        if neighbors:
            nx, ny = random.choice(neighbors)
            maze[ny][nx] = 0  # เปิดทางออก
            stack.append((nx, ny))
        else:
            stack.pop()

    # ลบกำแพงที่ไม่จำเป็นเพื่อให้ได้เส้นทาง
    for y in range(HEIGHT):
        for x in range(WIDTH):
            if maze[y][x] == 1:
                if x > 0 and maze[y][x-1] == 0:
                    maze[y][x] = 0
                if y > 0 and maze[y-1][x] == 0:
                    maze[y][x] = 0
    return maze

# ฟังก์ชันหาเส้นทางสั้นที่สุดด้วย A* (A-star)
def find_shortest_path(maze, start, end):
    # ค่าระยะทางจากจุดเริ่มต้น
    g_score = {start: 0}
    # ค่าระยะทางรวม (g + h)
    f_score = {start: heuristic(start, end)}
    # คิวความสำคัญ (heap)
    open_set = [(heuristic(start, end), start)]
    # พาสต์ที่เคยไป
    came_from = {}

    while open_set:
        current =