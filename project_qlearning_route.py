# project_qlearning_route.py
import numpy as np
import random
import matplotlib.pyplot as plt
from tqdm import trange

random.seed(0); np.random.seed(0)

# ---------- Environment ----------
H, W = 6, 6
start = (0, 0)
goal = (H-1, W-1)

def make_traffic_grid(H, W, base_noise=1.0):
    # traffic cost per cell: 0..4
    grid = np.random.poisson(lam=1.0, size=(H, W)).astype(float)
    # create a pattern: more traffic near center to simulate congestion
    for i in range(H):
        for j in range(W):
            dist_center = np.sqrt((i - (H-1)/2)**2 + (j - (W-1)/2)**2)
            grid[i,j] += max(0, 2.5 - 0.5*dist_center)  # bump center
    # normalize and clip
    grid = np.clip(grid, 0, 5)
    return grid

traffic_grid = make_traffic_grid(H,W)

def step(state, action):
    i,j = state
    if action == 0: # up
        ni, nj = max(0, i-1), j
    elif action == 1: # down
        ni, nj = min(H-1, i+1), j
    elif action == 2: # left
        ni, nj = i, max(0, j-1)
    else: # right
        ni, nj = i, min(W-1, j+1)
    next_state = (ni, nj)
    # reward: -1 per step minus traffic cost of destination cell
    reward = -1.0 - traffic_grid[ni, nj]
    done = (next_state == goal)
    if done:
        reward += 120.0  # big reward for reaching goal (net positive)
    return next_state, reward, done

# ---------- Q-Learning ----------
n_states = H*W
n_actions = 4
Q = np.zeros((H, W, n_actions))
alpha = 0.7
gamma = 0.95
epsilon = 0.3

def train_q(episodes=5000, max_steps=200):
    global Q
    Q = np.zeros((H,W,n_actions))
    rewards = []
    for ep in range(episodes):
        state = start
        total_r = 0
        for step_idx in range(max_steps):
            # epsilon-greedy
            if random.random() < epsilon:
                action = random.randrange(n_actions)
            else:
                action = int(np.argmax(Q[state[0], state[1], :]))
            next_state, r, done = step(state, action)
            # Q update
            best_next = np.max(Q[next_state[0], next_state[1], :])
            Q[state[0], state[1], action] += alpha * (r + gamma * best_next - Q[state[0], state[1], action])
            state = next_state
            total_r += r
            if done:
                break
        rewards.append(total_r)
        # optional: decay epsilon
        if (ep+1)%1000==0:
            print(f"Episode {ep+1}/{episodes}  avg reward (last100)={np.mean(rewards[-100:]):.2f}")
    return rewards

rewards = train_q(episodes=3000)

# ---------- Evaluate learned policy ----------
def policy_path(start):
    s = start
    path = [s]
    for _ in range(200):
        a = int(np.argmax(Q[s[0], s[1], :]))
        s, _, done = step(s,a)
        path.append(s)
        if done:
            break
    return path

path = policy_path(start)
print("Learned path length:", len(path))
print("Path:", path)

# ---------- Plots ----------
plt.figure(figsize=(6,5))
plt.imshow(traffic_grid, cmap='inferno', origin='upper')
plt.colorbar(label='Traffic cost')
plt.title('Traffic cost grid')
plt.scatter([start[1], goal[1]],[start[0], goal[0]], c=['green','blue'], marker='o')
for idx, p in enumerate(path):
    plt.text(p[1], p[0], str(idx), color='white', fontsize=6)
plt.gca().invert_yaxis()
plt.show()

# Learning curve
plt.plot(rewards)
plt.title("Episode returns during training")
plt.xlabel("Episode")
plt.ylabel("Return")
plt.show()

# Visualize policy arrows
arrow_map = {0:'↑',1:'↓',2:'←',3:'→'}
policy = np.full((H,W), ' ')
for i in range(H):
    for j in range(W):
        a = int(np.argmax(Q[i,j,:]))
        policy[i,j]= arrow_map[a]
print("Policy arrows (rows correspond to grid rows):")
for row in policy:
    print(' '.join(row))

# Save Q table
import pickle
with open("q_table.pkl", "wb") as f:
    pickle.dump(Q, f)
print("Q-table saved as q_table.pkl")
