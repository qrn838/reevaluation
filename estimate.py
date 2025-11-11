import numpy as np
from scipy.optimize import minimize
from numba import njit

from funcs import *


def updatepar(par, parnames, parvals):
    ''' Update parameter values in par of parameters in parnames '''

    for i,parval in enumerate(parvals):
        parname = parnames[i]
        setattr(par,parname,parval)     # It gives the attibute parname the new value parval, within the par class
    return par

def method_simulated_moments(model,est_par,theta0, bounds, weight):
    ''' Estimate the model using simulated moments'''
    # Check the parameters
    assert (len(est_par)==len(theta0)), 'Number of parameters and initial values do not match'

    if model.par.full_sample_estimation == True:  
        # Estimate using the full sample
        #options={'eps': 0.001, 'maxiter': 10000}
        obj_fun = lambda x: sum_squared_diff_moments_before_and_after(x,model,est_par,weight)
        res = minimize(obj_fun,theta0, method='Nelder-Mead', bounds = bounds, tol=0.001)
    else:
        # Estimate using only the before reform
        #options={'eps': 0.0001}
        obj_fun = lambda x: sum_squared_diff_moments(x,model,est_par,weight)
        res = minimize(obj_fun,theta0, method='Nelder-Mead', bounds = bounds)

    return res

def sum_squared_diff_moments(theta,model,est_par,weight=True):
    ''' Objective function for estimating the model before the reform using simulated moments'''
    #Update parameters
    par = model.par
    data = model.data
    par = updatepar(par,est_par,theta)

    # Solve the model
    model.allocate()
    model.solve()
    model.simulate()
    moments = model.sim.hazard[7:101]
    model.sim.hazard_before = model.sim.hazard[0:101]
    
    # Objective function
    weight_mat = data.weight_before   
    moments_before = data.hazard_before.values
    moments_before = moments_before.reshape(94)

    diff = (moments-moments_before)
   
    if weight:    # Weights are used
        res = (diff.T @ weight_mat @ diff)
    else:         # Identity matrix is used
        res = (diff.T @ np.eye(96) @ diff)
     
    return res

def model_moments_combined(model,est_par,theta):
    

    #Update parameters
    par = model.par
    sim = model.sim
    par = updatepar(par,est_par,theta)

    # print('par.rho:',par.rho)
    # print('par.sigma:',par.sigma)
    # print('par.beta:',par.beta)
    # print('par.kappa:',par.kappa)
    # print('par.gamma:',par.gamma)
    # print('par.alpha:',par.alpha)
    # print('par.eta:',par.eta)
    # print('par.delta_0', par.delta_0)
    # print('par.delta_1', par.delta_1)
    # print('par.delta_2', par.delta_2)

    # Solve model after
    par.after_reform = 1
    model.allocate()
    model.solve()
    model.simulate()
    moments_after_model = sim.hazard[7:101]
    sim.hazard_after = sim.hazard[0:101]

    # Solve the model before
    par.after_reform = 0
    model.allocate()
    model.solve()
    model.simulate()
    moments_before_model = sim.hazard[7:101]
    sim.hazard_before = sim.hazard[0:101]

    # Combine model results from before and after refor
    model_moments = np.concatenate((moments_before_model, moments_after_model)) 

    #Set paramters to before reform again
    par.after_reform = 1
    model.allocate() 

    return model_moments

def sum_squared_diff_moments_before_and_after(theta,model,est_par,weight=True):
    ''' Objective function for estimating the model on the full sample using simulated moments'''

    #Update parameters
    data = model.data

    model_moments = model_moments_combined(model,est_par,theta)   


    ###### Combine data moments from before and after reform ###########

    weight_mat = data.weight_mat
    
    moments_before = data.hazard_before.values
    moments_before = moments_before.reshape(94)

    moments_after = data.hazard_after.values
    moments_after = moments_after.reshape(94)

    data_moments = np.concatenate((moments_before, moments_after))
    ###############################################################


    diff = (model_moments-data_moments).reshape(188,1)

    if weight:  # Weights are used
        res = (diff.T @ weight_mat @ diff) 
    else:           # Identity matrix is used
        res = (diff.T @ np.eye(188) @ diff)

    # print(res)
    return res

def goodness_of_fit(theta, model, est_par):
    ''' Calculate the goodness of fit for the estimated model'''

    #Update parameters
    par = model.par
    data = model.data
    par = updatepar(par,est_par,theta)

    # Solve the model
    model.allocate()
    model_moments = model_moments_combined(model,est_par,theta)  

    # Objective function
    weight_mat = data.weight_mat
    moments_before = data.moments_before
    moments_before = moments_before.reshape(35)

    moments_after = data.moments_after
    moments_after = moments_after.reshape(35)

    data_moments = np.concatenate((moments_before, moments_after))

    diff = (model_moments-data_moments)

    res = (diff.T @ weight_mat @ diff)

    return res