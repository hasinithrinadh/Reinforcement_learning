"""
Reinforcement Learning-Based Competitive Pricing Optimization
Two competing food delivery platforms learn delivery-fee strategies via
independent Q-learning in a simulated market.

Run:  python pricing.py
Output: console summary + rl_pricing_results.png + training_log.csv
"""
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

rng = np.random.default_rng(42)

# ---------------------------------------------------------------------------
# 1. BUSINESS ENVIRONMENT: two competing platforms
# ---------------------------------------------------------------------------
PLATFORMS = {
    "QuickBite": dict(brand=1.00, cost_per_order=45.0),  # stronger brand, cheaper logistics
    "FoodieGo":  dict(brand=0.85, cost_per_order=50.0),
}
NAMES = list(PLATFORMS)
MARKET_SIZE = 10_000      # potential customers browsing per day
AVG_ORDER_VALUE = 400.0   # Rs
COMMISSION = 0.20         # share of order value charged to restaurants
PRICE_SENS = 0.06         # customer sensitivity to delivery fee (per Rs)
NOISE_SD = 0.03           # daily demand noise (fraction of expected orders)

# ---------------------------------------------------------------------------
# 2. ACTION SPACE: delivery fee options (Rs)
# ---------------------------------------------------------------------------
FEES = np.array([0, 10, 20, 30, 40, 50])
N_ACTIONS = len(FEES)

# ---------------------------------------------------------------------------
# 3. DEMAND MODEL: multinomial logit with an "outside option" (cook at home)
# ---------------------------------------------------------------------------
def expected_orders(fee_a, fee_b):
    u = np.array([
        PLATFORMS[NAMES[0]]["brand"] - PRICE_SENS * fee_a,
        PLATFORMS[NAMES[1]]["brand"] - PRICE_SENS * fee_b,
    ])
    expu = np.exp(u)
    share = expu / (1.0 + expu.sum())      # outside option utility = 0
    return MARKET_SIZE * share

# ---------------------------------------------------------------------------
# 4. MARKET SIMULATOR: demand -> revenue -> profit
# ---------------------------------------------------------------------------
def market_step(fee_a, fee_b, noisy=True):
    orders = expected_orders(fee_a, fee_b)
    if noisy:
        orders = orders * (1 + rng.normal(0, NOISE_SD, 2))
    orders = np.maximum(orders, 0)
    fees = np.array([fee_a, fee_b])
    cost = np.array([PLATFORMS[n]["cost_per_order"] for n in NAMES])
    revenue = orders * (fees + COMMISSION * AVG_ORDER_VALUE)
    profit = orders * (fees + COMMISSION * AVG_ORDER_VALUE - cost)
    return orders, revenue, profit

# ---------------------------------------------------------------------------
# 5. REINFORCEMENT LEARNING: independent Q-learning agents
#    State  = (last fee index of A, last fee index of B)
#    Action = choose next delivery fee index
#    Reward = daily profit (scaled to Rs thousands)
# ---------------------------------------------------------------------------
class QAgent:
    def __init__(self, alpha=0.1, gamma=0.9):
        self.Q = np.zeros((N_ACTIONS, N_ACTIONS, N_ACTIONS))
        self.alpha, self.gamma = alpha, gamma

    def act(self, state, eps):
        if rng.random() < eps:
            return int(rng.integers(N_ACTIONS))
        q = self.Q[state]
        return int(rng.choice(np.flatnonzero(q == q.max())))

    def update(self, s, a, r, s_next):
        target = r + self.gamma * self.Q[s_next].max()
        self.Q[s][a] += self.alpha * (target - self.Q[s][a])


def train(n_steps=60_000, eps_start=1.0, eps_end=0.02, decay_frac=0.7):
    agents = [QAgent(), QAgent()]
    state = (int(rng.integers(N_ACTIONS)), int(rng.integers(N_ACTIONS)))
    log = []
    decay_steps = n_steps * decay_frac
    for t in range(n_steps):
        eps = max(eps_end, eps_start - (eps_start - eps_end) * t / decay_steps)
        a = [agents[i].act(state, eps) for i in range(2)]
        orders, revenue, profit = market_step(FEES[a[0]], FEES[a[1]])
        next_state = (a[0], a[1])
        for i in range(2):
            agents[i].update(state, a[i], profit[i] / 1000.0, next_state)
        log.append([t, eps, FEES[a[0]], FEES[a[1]], *orders, *revenue, *profit])
        state = next_state
    cols = ["step", "epsilon", "fee_A", "fee_B", "orders_A", "orders_B",
            "revenue_A", "revenue_B", "profit_A", "profit_B"]
    return agents, pd.DataFrame(log, columns=cols)

# ---------------------------------------------------------------------------
# 6. EVALUATION
# ---------------------------------------------------------------------------
def payoff_tables():
    PA = np.zeros((N_ACTIONS, N_ACTIONS))
    PB = np.zeros((N_ACTIONS, N_ACTIONS))
    for i, fa in enumerate(FEES):
        for j, fb in enumerate(FEES):
            _, _, p = market_step(fa, fb, noisy=False)
            PA[i, j], PB[i, j] = p
    return PA, PB


def pure_nash(PA, PB):
    eq = []
    for i in range(N_ACTIONS):
        for j in range(N_ACTIONS):
            if PA[i, j] >= PA[:, j].max() - 1e-9 and PB[i, j] >= PB[i, :].max() - 1e-9:
                eq.append((i, j))
    return eq


def greedy_rollout(agents, n=200):
    """Play greedy policies from several starts; return the converged fee pair."""
    state = (0, 0)
    seen = []
    for _ in range(n):
        a = [int(np.argmax(agents[i].Q[state])) for i in range(2)]
        state = (a[0], a[1])
        seen.append(state)
    return seen[-1], seen[-20:]


def main():
    print("Training Q-learning agents ...")
    agents, df = train()
    df.to_csv("training_log.csv", index=False)

    PA, PB = payoff_tables()
    nash = pure_nash(PA, PB)
    joint = np.unravel_index((PA + PB).argmax(), PA.shape)

    final, tail = greedy_rollout(agents)
    last = df.tail(5000)

    print("\n=== Environment ===")
    for n, p in PLATFORMS.items():
        print(f"{n}: brand strength={p['brand']}, cost/order=Rs{p['cost_per_order']}")
    print(f"Fee actions (Rs): {FEES.tolist()} | market size={MARKET_SIZE}/day | "
          f"AOV=Rs{AVG_ORDER_VALUE:.0f} | commission={COMMISSION:.0%}")

    print("\n=== Learned strategy (greedy policy) ===")
    print(f"QuickBite fee = Rs{FEES[final[0]]}, FoodieGo fee = Rs{FEES[final[1]]}")
    _, rev, prof = market_step(FEES[final[0]], FEES[final[1]], noisy=False)
    print(f"Daily profit  -> QuickBite Rs{prof[0]:,.0f} | FoodieGo Rs{prof[1]:,.0f}")

    print("\n=== Last 5,000 training steps (mean) ===")
    print(f"Avg fee    : A Rs{last.fee_A.mean():.1f} | B Rs{last.fee_B.mean():.1f}")
    print(f"Avg profit : A Rs{last.profit_A.mean():,.0f} | B Rs{last.profit_B.mean():,.0f}")
    print(f"Avg revenue: A Rs{last.revenue_A.mean():,.0f} | B Rs{last.revenue_B.mean():,.0f}")

    print("\n=== Benchmarks ===")
    for i, j in nash:
        print(f"Nash equilibrium: A Rs{FEES[i]}, B Rs{FEES[j]} -> "
              f"profits Rs{PA[i, j]:,.0f} / Rs{PB[i, j]:,.0f}")
    i, j = joint
    print(f"Joint-profit maximum (collusive): A Rs{FEES[i]}, B Rs{FEES[j]} -> "
          f"profits Rs{PA[i, j]:,.0f} / Rs{PB[i, j]:,.0f}")

    # ---------------- plots ----------------
    w = 1000
    roll = df[["profit_A", "profit_B", "fee_A", "fee_B"]].rolling(w).mean()
    fig, ax = plt.subplots(2, 2, figsize=(13, 9))

    ax[0, 0].plot(roll.profit_A, label="QuickBite")
    ax[0, 0].plot(roll.profit_B, label="FoodieGo")
    ax[0, 0].set(title="Learning curve: daily profit (1000-step avg)",
                 xlabel="Training step", ylabel="Profit (Rs)")
    ax[0, 0].legend()

    ax[0, 1].plot(roll.fee_A, label="QuickBite")
    ax[0, 1].plot(roll.fee_B, label="FoodieGo")
    ax[0, 1].set(title="Delivery fee strategy over time (1000-step avg)",
                 xlabel="Training step", ylabel="Fee (Rs)")
    ax[0, 1].legend()

    im = ax[1, 0].imshow(PA + PB, cmap="viridis", origin="lower")
    ax[1, 0].set(title="Total market profit by fee pair (Rs)",
                 xlabel="FoodieGo fee", ylabel="QuickBite fee",
                 xticks=range(N_ACTIONS), yticks=range(N_ACTIONS),
                 xticklabels=FEES, yticklabels=FEES)
    for i, j in nash:
        ax[1, 0].plot(j, i, "r*", ms=14, label="Nash")
    ax[1, 0].plot(final[1], final[0], "wo", ms=9, mfc="none", label="RL result")
    ax[1, 0].legend(loc="upper right")
    fig.colorbar(im, ax=ax[1, 0])

    x = np.arange(2)
    ax[1, 1].bar(x - 0.2, [last.profit_A.mean(), last.profit_B.mean()], 0.4, label="RL (last 5k steps)")
    ni, nj = nash[0]
    ax[1, 1].bar(x + 0.2, [PA[ni, nj], PB[ni, nj]], 0.4, label="Nash")
    ax[1, 1].set(title="Profit: RL vs Nash", xticks=x, xticklabels=NAMES, ylabel="Profit (Rs)")
    ax[1, 1].legend()

    plt.tight_layout()
    plt.savefig("rl_pricing_results.png", dpi=130)
    print("\nSaved rl_pricing_results.png and training_log.csv")


if __name__ == "__main__":
    main()