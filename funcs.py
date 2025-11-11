import numpy as np
from scipy.special import expit

def benefit_t(t, t_c, r, par):
    """
    Returns the benefit level at time t and health h.
    Before t_c, the benefit is par.b_sick.
    At t_c, a one-time draw determines if the benefit is reduced, and that outcome
    is stored in par.benefit_outcome.
    For t > t_c, the stored outcome is returned.
    
    Parameters:
        t (int): Current time period.
        h (float): Current health (unused in the caching version but could be used in delta_t).
        par: Parameter object with attributes:
             - b_sick: Full benefit level.
             - b_reduced: Reduced benefit level.
             - t_c: Reassessment period.
             - delta_t(h, par): Function returning probability of reduction.
             
    Returns:
        float: Benefit level at time t.
    """
    if t < t_c:
        return par.b_sick
    else:
        if r == 0:
            return par.b_sick
        elif r == 1:
            return par.b_reduced
        else:
            return par.eps
        
def delta_t(h, par):
    # Compute utilities:
    U0 = 0  # baseline
    U1 = par.delta0_1 + par.delta1_1 * h + par.delta2_1 * h**2
    U2 = par.delta0_2 + par.delta1_2 * h + par.delta2_2 * h**2

    # Compute the exponentials for the softmax
    exp0 = np.exp(U0)
    exp1 = np.exp(U1)
    exp2 = np.exp(U2)

    # Denomintor of the softmax
    denom = exp0 + exp1 + exp2

    # Compute probabilities for each outcome
    p0 = exp0 / denom  # probability of highest benefit
    p1 = exp1 / denom  # probability of lower benefit
    p2 = exp2 / denom  # probability of zero benefit

    # Ensure probabilities sum to 1
    assert np.all(np.isclose(p0 + p1 + p2, 1)), "Probabilities do not sum to 1"

    return p0, p1, p2

# def delta_t_reduced(h,par):
#     """
#     Calculate the probability of benefit reduction at health level h.

#     Parameters:
#         h (float): Current health value (should be in (0,1)).
#         par.delta_0 (float): Intercept of the probability function.
#         par.delta_1 (float): Slope of the probability function.

#     Returns:
#         float: Probability of benefit reduction.
#     """
#     return par.delta_0 + par.delta_1 * h

# def delta_t_out(h,par):
#     """
#     Calculate the probability of benefit reduction at health level h.

#     Parameters:
#         h (float): Current health value (should be in (0,1)).
#         par.delta_0 (float): Intercept of the probability function.
#         par.delta_1 (float): Slope of the probability function.

#     Returns:
#         float: Probability of benefit exastion.
#     """
#     return delta_t_reduced(h,par) + par.delta_2 * h
       
def update_health(h, par):
    """
    Update health using a logistic AR(1) process.
    
    Parameters:
        h (float): Current health value (should be in (0,1)).
        par.rho (float): Persistence parameter.
        par.sigma (float): Standard deviation of the shock.
        
    Returns:
        float: Next period's health value.
    """
    # Ensures h is strictly between 0 and 1 to avoid log(0) or division by zero
    h = np.clip(h, 1e-6, 1-1e-6)
    
    # Transforms health to the unbounded latent variable z using the logit transformation
    z = np.log(h / (1 - h))
    
    # Draws a shock from a normal distribution
    epsilon = np.random.normal(0, par.sigma)
    
    # Updates the latent variable with an AR(1) process
    z_next = par.rho * z + epsilon
    
    # Transforms back to the (0,1) scale using the logistic function
    h_next = np.exp(z_next) / (1 + np.exp(z_next))
    
    return h_next

def work_cost_t(h, kappa, par):
    """
    Calculate the cost of working at time t.
    
    Parameters:
        h (float): Current health value (should be in (0,1)).
        par.kappa (float): Cost level parameter.
        par.gamma (float): Cost curvature parameter.
        
    Returns:
        float: Cost of working at time t.
    """
    return kappa * (1 - h)**(1/par.gamma)

def reassessment_cost_t(h, par):
    return 0.5 * h

def utility_t(d, h, t, t_c, r, kappa, par, use_bias=True):
    """
    Calculate the utility of working at time t.
    
    Parameters:
        d (int): Indicator for whether the agent is on leave or not.
        h (float): Current health value (should be in (0,1)).
        t (int): Current time period.
        par.w (float): Wage level.
        
    Returns:
        float: Utility at time t.
    """
    if d == 0: # on leave
        # if t == t_c:
        #     return np.log(benefit_t(t, t_c, r, par) - reassessment_cost_t(h, par))
        # else:
        #     return np.log(benefit_t(t, t_c, r, par))
        return np.log(benefit_t(t, t_c, r, par))
    else:
         # When making the decision, use the perceived wage
        w = par.w + par.bias if use_bias else par.w
        return np.log(max(w - work_cost_t(h, kappa, par), par.eps))

def discretize_health_logistic_AR1(par):
    """
    Tauchen (1986) method to approximate an AR(1) process:
        z_{t+1} = rho*z_t + epsilon_{t+1},  epsilon ~ N(0, sigma^2).
    
    Parameters
    ----------
    par.N : int
        Number of grid points.
    par.mu : float
        Unconditional mean of z if relevant. Often set to 0 if you center z_t around 0.
    par.rho : float
        AR(1) coefficient.
    par.sigma : float
        Standard deviation of the error term epsilon.
    par.m : float
        Range parameter (how many stdevs to cover on each side).
    
    Returns
    -------
    h_grid : ndarray, shape (N,)
        Discrete grid for h.
    P : ndarray, shape (N,N)
        Transition matrix. P[i,j] = prob(z_{t+1} = z_grid[j] | z_t = z_grid[i]).
    """
    # 1) Long-run std dev of z_t (for stationary AR(1))
    #    If z_t ~ AR(1), Var(z) = sigma^2 / (1 - rho^2) in stationary case.
    #    We'll pick the grid around mu +/- m * std(z).
    std_z = np.sqrt(par.sigma**2 / (1 - par.rho**2))
    
    # 2) Create the z grid
    z_min = par.mu - par.m * std_z
    z_max = par.mu + par.m * std_z
    z_grid = np.linspace(z_min, z_max, par.n)
    
    # 3) Step size
    step = (z_max - z_min) / (par.n - 1)
    
    # 4) Initialize transition matrix
    P = np.zeros((par.n, par.n))
    
    # 5) Fill transition probabilities
    for i in range(par.n):
        for j in range(par.n):
            # The midpoint between z_grid[j] and z_grid[j+1]
            if j == 0:
                z_left  = -1e+10
                z_right = (z_grid[0] + z_grid[1]) / 2.0
            elif j == par.n-1:
                z_left  = (z_grid[par.n-2] + z_grid[par.n-1]) / 2.0
                z_right = 1e+10
            else:
                z_left  = (z_grid[j-1] + z_grid[j]) / 2.0
                z_right = (z_grid[j]   + z_grid[j+1]) / 2.0
            
            # Mean of next z given current z_grid[i]
            mean_next = par.rho * z_grid[i]
            
            # Probability that z_{t+1} falls in [z_left, z_right]
            P[i, j] = (0.5 *
                       (1.0 + 
                        np.math.erf((z_right - mean_next) / (np.sqrt(2) * par.sigma)))
                      ) \
                      - (0.5 *
                         (1.0 + 
                          np.math.erf((z_left - mean_next) / (np.sqrt(2) * par.sigma)))
                        )
    # h_grid = np.exp(z_grid) / (1.0 + np.exp(z_grid))
    h_grid = expit(z_grid)  # Logistic transformation to get h in (0,1)
    return h_grid, P

def solve_steady_state_work(par):
    # (Same as before; work does not depend on r.)
    V = np.zeros((par.n,par.kappa_size))
    for i, h in enumerate(par.grid):
        for k, kappa in enumerate(par.kappa):
            net_income = max(par.w - work_cost_t(h, kappa, par), par.eps)
            V[i,k] = np.log(net_income)
    tol = 1e-6
    diff = 1.0
    while diff > tol:
        V_new = np.zeros((par.n,par.kappa_size))
        for i, h in enumerate(par.grid):
            for k, kappa in enumerate(par.kappa):
                u = utility_t(1, h, 0, 0, 0, kappa, par)  # work branch; r is irrelevant here
                cont_value = np.dot(par.transition[i, :], V[:,k])
                V_new[i,k] = u + par.beta * cont_value
        diff = np.max(np.abs(V_new - V))
        V = V_new.copy()
    return V

def solve_steady_state_sickness_optimal_HtM(par, V_E, r):
    """
    Solves for the steady-state value function of sickness leave V^S(h, r),
    where the agent optimally chooses between staying on sick leave or returning to work.

    Parameters:
      par: Parameter object containing wages, benefits, transition matrices, etc.
      V_E_ss: Steady-state employment value function V^E_ss(h).
      r: Benefit reduction indicator (0 = full benefits, 1 = reduced benefits).

    Returns:
      V_S: Steady-state sickness leave value function V^S(h, r).
      policy_S: Policy function indicating probability of staying on sick leave (1 = remain, 0 = transition).
    """
    
    V_S = np.zeros((par.n, par.t_c_size, par.kappa_size))  # Initialize value function
    policy_S = np.zeros((par.n, par.t_c_size, par.kappa_size))  # Policy function (1 = stay, 0 = transition)
    
    tol = 1e-6
    diff = 1.0
    
    while diff > tol:
        V_S_new = np.zeros_like(V_S)
        
        for i, h in enumerate(par.grid):
            for i_t, tc in enumerate(par.t_c):
                for i_k, k in enumerate(par.kappa):
                    # Utility from sick leave benefits
                    u_s = utility_t(0, h, tc, tc, r, k, par)
                    
                    # Expected continuation value IF staying on sickness leave
                    cont_value_s = np.dot(par.transition[i, :], V_S[:,i_t,i_k])
                    V_S_stay = u_s + par.beta * cont_value_s

                    # Expected value IF transitioning to work
                    V_S_work = V_E[i,i_k]  # If transitioning to work, get steady-state employment value

                    # Solve for optimal choice: Stay or transition?
                    if V_S_stay >= V_S_work:
                        V_S_new[i,i_t,i_k] = V_S_stay
                        policy_S[i,i_t,i_k] = 0  # Stay on sick leave
                    else:
                        V_S_new[i,i_t,i_k] = V_S_work
                        policy_S[i,i_t,i_k] = 1  # Transition to work
        
        diff = np.max(np.abs(V_S_new - V_S))
        V_S = V_S_new.copy()
    return V_S, policy_S

def draw_next_state(current_idx, par):
    """
    Draw a new health state index given the current state index and transition matrix P.
    
    Args:
      current_idx: The index of the current health state.
      P: Transition matrix of shape (n, n).
      
    Returns:
      next_idx: An integer index of the next health state.
    """
    P = par.transition

    cumulative = np.cumsum(P[current_idx, :])
    r = np.random.rand()
    next_idx = np.searchsorted(cumulative, r)
    return next_idx



def compute_hazard(action_sim):
    """
    action_sim: array with 0 = sick, 1 = work
    hazard[t] = fraction who go from sick (0) at t to work (1) at t+1
    """
    N, T = action_sim.shape
    hazard = np.zeros(T-1)
    
    for t in range(T-1):
        # Identify individuals on sick leave at time t (0).
        at_risk = (action_sim[:, t] == 0)
        num_at_risk = np.sum(at_risk)

        if num_at_risk > 0:
            # Count those who switch from 0 at t to 1 at t+1.
            exits = np.sum((action_sim[:, t] == 0) & (action_sim[:, t+1] == 1))
            hazard[t] = exits / num_at_risk
        else:
            hazard[t] = 0.0

    return hazard

def value_of_reemployment(par, V_E_ss):
    """
    Computes V^E(h, j) using backward induction from the steady-state employment value.

    Parameters:
      par: Parameter object containing wage, health transition matrix, etc.
      V_E_ss: Steady-state employment value function.

    Returns:
      V_E: Employment value function V^E(h, j) for each period and health level.
    """
    
    V_E = np.zeros((par.T_emp, par.n, par.kappa_size))  # Store values for each period and health state
    
    # Start from the steady-state value at T (assuming long-run convergence)
    V_E[par.T_emp-1, :,:] = V_E_ss
    
    for j in range(par.T-2, -1, -1):  # Backward induction from T-1 to 0
        for i, h in enumerate(par.grid):
            for k, kappa in enumerate(par.kappa):
                u = utility_t(1, h, j, 0, 0, kappa, par)
                cont_value = np.dot(par.transition[i, :], V_E[j+1, :,k])
                V_E[j, i] = u + par.beta * cont_value  # Bellman update
    
    return V_E[0, :, :]  # Return the value function at time 0


