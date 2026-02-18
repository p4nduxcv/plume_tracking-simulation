from ocean_env import OceanEnv
from robot_agent import Robot
import matplotlib.pyplot as plt
from phiml import backend
import numpy as np
import os

# Print backend to confirm GPU usage
print(f"Running on: {backend.default_backend()}")

# 1. Initialize
# 100x100 grid. Source is at y=10.
env = OceanEnv(size=100)
bot = Robot(start_x=50, start_y=80)

history_x = []
history_y = []

# 2. Simulation Loop (300 steps)
print("Starting Simulation...")
for t in range(300):
    env.update()

    # Robot Senses & Moves
    conc = env.get_concentration_at(bot.pos[0], bot.pos[1])
    bot.decide_move(conc)

    # Record Data
    history_x.append(bot.pos[0])
    history_y.append(bot.pos[1])

print("Simulation Complete. Generating Graph...")

# 3. VISUALIZATION
# Create a figure
plt.figure(figsize=(10, 10))

# --- LAYER 1: THE PLUME (Background) ---
smoke_data = env.smoke.values.numpy('y,x')
plt.imshow(smoke_data, origin='lower', cmap='Blues', alpha=0.6, vmin=0, vmax=0.5)
plt.colorbar(label="Chemical Concentration")

# --- LAYER 2: THE ROBOT PATH (Foreground) ---
plt.plot(history_x, history_y, '-', color='black', linewidth=1.5, label='Robot Trajectory')

# --- LAYER 3: MARKERS & ARROWS ---
# Start (Green Star)
plt.scatter(history_x[0], history_y[0], c='green', s=200, marker='*', edgecolors='black', zorder=10, label='Start')
# End (Red X)
plt.scatter(history_x[-1], history_y[-1], c='red', s=150, marker='X', edgecolors='black', zorder=10, label='End')

# Direction Arrows (Every 10th step)
step = 10
u = np.diff(history_x)
v = np.diff(history_y)
plt.quiver(history_x[:-1:step], history_y[:-1:step], u[::step], v[::step],
           color='red', scale=20, width=0.005, headwidth=4, zorder=5, label='Direction')

# --- FORMATTING ---
buffer = 15
plt.xlim(min(history_x) - buffer, max(history_x) + buffer)
plt.ylim(min(history_y) - buffer, max(history_y) + buffer)

plt.title(f"Robot Tracking Behavior inside Chemical Plume\n(t=300 steps)")
plt.xlabel("X Position")
plt.ylabel("Y Position")
plt.legend(loc='upper right')
plt.grid(True, linestyle='--', alpha=0.3)

# 4. SAVE & SHOW
output_filename = "plume_and_robot_popup.png"
plt.savefig(output_filename, dpi=150)
print(f"Image saved to: {os.path.abspath(output_filename)}")

print("Opening Window...")
plt.show()