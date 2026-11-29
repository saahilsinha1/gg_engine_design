from rocketcea.cea_obj_w_units import CEA_Obj
from rocketcea.cea_obj import add_new_fuel
import numpy as np
import CoolProp.CoolProp as cp

#---------------------------# INPUTS #---------------------------#

THRUST = 1000 * 4.44822 # N, Engine Thrust (CONVERT from LBF to N)

P_C = 500 * 6894.76 # Pa, MCC Chamber Pressure (CONVERT from PSIA to PA)
P_GG = 400 * 6894.76 # Pa, GG Chamber Pressure (CONVERT from PSIA to PA)
P_E = 13.7 * 6894.76 # Pa, Nozzle Exit Pressure (CONVERT from PSIA to PA)
P_TE = 20 * 6894.76 # Pa, Turbine Exit Pressure (CONVERT from PSIA to PA)
P_I = 100 * 6894.76 # Pa, Tank Pressure (CONVERT from PSIA to PA)

DP_RGN = 150 * 6894.76 # Pa, DP Across Regen Channels (CONVERT from PSID to PA)
DP_MFV = 50 * 6894.76 # Pa, DP Across MFV and Ducting (CONVERT from PSID to PA)
DP_MOV = 50 * 6894.76 # Pa, DP Across MOV and Ducting (CONVERT from PSID to PA)

T_GG = 800 # K, GG Chamber Temperature
T_OX_IN = 93.3 # K, Inlet Oxidizer Temperature
T_FU_IN = 300 # K, Inlet Fuel Temperature

MR = 1.1 # MCC Mixture Ratio

W_ETH = 0.75 # Weight % Ethanol in Fuel Mixture
W_WAT = 0.25 # Weight % Water in Fuel Mixture

# --------------------------------------- #
# Fuel card used for CEA object generation
card_str = f"""
fuel C2H5OH(L)   C 2 H 6 O 1  wt%={W_ETH*100}
h,cal=-66370.0      t(k)={T_FU_IN}       
fuel water H 2.0 O 1.0  wt%={W_WAT*100}
h,cal=-68308.  t(k)={T_FU_IN} rho,g/cc = 0.9998"""
add_new_fuel( 'Eth75', card_str )
# --------------------------------------- #

ETA_CSTAR = 0.95 # CStar Efficiency
ETA_CF = 0.95 # Thrust Coefficient Efficiency
ETA_FTURB = 0.3 # Turbine Isentropic Efficiency
ETA_OPUMP = 0.3 # Oxidizer Pump Isentropic Efficiency
ETA_FPUMP = 0.3 # Fuel Pump Isentropic Efficiency

INJ_STIFF_MCC = 0.2 # Injector Stiffness of Main Injector
INJ_STIFF_GG = 0.2 # Injector Stiffness of GG Injector

#---------------------------# MCC Sizing #---------------------------#

# --------------------------------------- #
# MCC CEA object initialization
C = CEA_Obj(oxName='LOX', fuelName='Eth75', fac_CR=4,
            pressure_units="Pa",
            cstar_units="m/s",
            temperature_units="K",
            density_units="kg/m^3",
            specific_heat_units="J/kg-K",
            viscosity_units="poise")
# --------------------------------------- #

a_r = C.get_eps_at_PcOvPe(Pc=P_C, MR=MR, PcOvPe=P_C/P_E) # Nozzle Area Ratio
cstar = C.get_Cstar(Pc=P_C, MR=MR) * ETA_CSTAR # m/s, Cstar with Efficiency Applied
ctau = C.get_PambCf(Pamb=P_E, Pc=P_C, MR=MR, eps=a_r)[0] * ETA_CF # Thrust Coefficient with Efficiency Applied
mdot_mcc = THRUST/(cstar*ctau) # kg/s, MCC Total Mass Flow
mdot_mcc_fu = mdot_mcc/(1+MR) # kg/s, MCC Fuel Mass Flow
mdot_mcc_ox = mdot_mcc - mdot_mcc_fu # kg/s, MCC Ox Mass Flow

#---------------------------# GG Initial Sizing #---------------------------#

# --------------------------------------- #
# GG CEA object initialization
C = CEA_Obj(oxName='LOX', fuelName='Eth75',
            pressure_units="Pa",
            cstar_units="m/s",
            temperature_units="K",
            density_units="kg/m^3",
            specific_heat_units="J/kg-K",
            viscosity_units="poise")
# --------------------------------------- #

mr_gg_sweep = np.linspace(0.05,0.25,200) # Generate array of potential gg MRs 
T_gg_sweep = np.zeros(len(mr_gg_sweep)) # Generate empty array with same dimensions as MR array
for i in range(len(mr_gg_sweep)):
    T_gg_sweep[i] = C.get_Temperatures(Pc=P_GG,MR=mr_gg_sweep[i])[0] # Calculate GG temp for each MR in the array
mr_gg = mr_gg_sweep[np.abs(T_gg_sweep - T_GG).argmin()] # Set MR to be the temperature in the sweep closest to target temp

cp_gg = C.get_Chamber_Cp(Pc=P_GG,MR=mr_gg) # Calculate Cp for GG chamber gas
gamma_gg = C.get_Chamber_MolWt_gamma(Pc=P_GG,MR=mr_gg)[1] # Calculate gamma for GG chamber gas

p_opump_out = P_C + P_C*INJ_STIFF_MCC + DP_MOV # Estimate ox pump outlet pressure from pressure ladder
p_fpump_out = P_C + P_C*INJ_STIFF_MCC + DP_MFV + DP_RGN # Estimate fuel pump outlet pressure from pressure ladder

rho_ox_in = cp.PropsSI("D", "T", T_OX_IN, "P", P_I, "Oxygen") # Find density of oxidizer at pump inlet

state = cp.AbstractState("HEOS", "Ethanol&Water")
state.set_mass_fractions([W_WAT, W_ETH])  
state.update(cp.PT_INPUTS, P_I, T_FU_IN)
rho_fu_in = state.rhomass() # Find density of fuel at pump inlet

# --------------------------------------- #
# Estimation of gg mdot based on NASA TM X-64749 
# A SIMPLE PERFORMANCE CALCULATION METHOD FOR LH2/LOX ENGINES WITH DIFFERENT POWER CYCLES
# https://ntrs.nasa.gov/api/citations/19730016059/downloads/19730016059.pdf

mdot_gg = ((mdot_mcc*((p_opump_out/rho_ox_in) + (1/MR)*(p_fpump_out/rho_fu_in)))/
             ((1+1/MR)*ETA_FTURB*np.average([ETA_FPUMP,ETA_OPUMP])*cp_gg*T_GG*(1-(P_TE/P_GG)**((gamma_gg-1)/gamma_gg)))) 
# --------------------------------------- #

#---------------------------# GG Iterative Sizing #---------------------------#

err_mdot_gg, tol_mdot_gg = 1, 1e-05 # Initial definition of mdot error and tolerance 
iter_ct, max_iter = 0, 20 # Initial definition of iteration counter 

mdot_gg_fu = mdot_gg/(1+mr_gg) # Estimate GG fuel mdot
mdot_gg_ox = mdot_gg - mdot_gg_fu # Estimate GG ox mdot

while(err_mdot_gg >= tol_mdot_gg):

    iter_ct += 1 # Increment iteration counter
    if iter_ct > max_iter:
        raise RuntimeError(f"GG mdot did not converge (err = {err_mdot_gg:.2e})") # Error out if max iterations reached
    
    mdot_gg_old = mdot_gg # Define previous mdot for error comparison

    dH_opump = (mdot_gg_ox+mdot_mcc_ox)*((p_opump_out-P_I)/rho_ox_in)*(1/ETA_OPUMP) # Recalculate work required to drive ox pump
    dH_fpump = (mdot_gg_fu+mdot_mcc_fu)*((p_fpump_out-P_I)/rho_fu_in)*(1/ETA_FPUMP) # Recalculate work required to drive fuel pump
    dH_fturb = dH_opump + dH_fpump # Recalculate work required by the turbine

    # --------------------------------------- #
    # Calculation of mdot in GG required from turbine work based on NASA TM X-64749 
    # A SIMPLE PERFORMANCE CALCULATION METHOD FOR LH2/LOX ENGINES WITH DIFFERENT POWER CYCLES
    # De Saint-Venant–Wantzel Equation
    # https://ntrs.nasa.gov/api/citations/19730016059/downloads/19730016059.pdf

    mdot_gg = dH_fturb/(ETA_FTURB*cp_gg*T_GG*(1-(P_TE/P_GG)**((gamma_gg-1)/gamma_gg))) 
    # --------------------------------------- #

    mdot_gg_fu = mdot_gg/(1+mr_gg) # Update fuel mdot required in GG
    mdot_gg_ox = mdot_gg - mdot_gg_fu # Update ox mdot required in GG

    err_mdot_gg = abs(mdot_gg - mdot_gg_old)/mdot_gg # Calculate error based on comparison to previous iteration


#---------------------------# Output Calculations #---------------------------#

mdot_total_ox = mdot_mcc_ox + mdot_gg_ox
mdot_total_fu = mdot_mcc_fu + mdot_gg_fu
mdot_total = mdot_total_ox + mdot_total_fu
shaft_work = dH_fturb/1000 # kW 

print("")
print("----------------------- ENGINE BALANCE OUTPUT -----------------------")
print(f"TOTAL MDOT:         {mdot_total:.3f} kg/s ({mdot_total*2.20462:.3f} lbm/s)")
print(f"TOTAL FUEL MDOT:    {mdot_total_fu:.3f} kg/s ({mdot_total_fu*2.20462:.3f} lbm/s)")
print(f"TOTAL OX MDOT:      {mdot_total_ox:.3f} kg/s ({mdot_total_ox*2.20462:.3f} lbm/s)")
print("")
print(f"MCC MDOT:           {mdot_mcc:.3f} kg/s ({mdot_mcc*2.20462:.3f} lbm/s)")
print(f"MCC FUEL MDOT:      {mdot_mcc_fu:.3f} kg/s ({mdot_mcc_fu*2.20462:.3f} lbm/s)")
print(f"MCC OX MDOT:        {mdot_mcc_ox:.3f} kg/s ({mdot_mcc_ox*2.20462:.3f} lbm/s)")
print("")
print(f"GG MDOT:            {mdot_gg:.3f} kg/s ({mdot_gg*2.20462:.3f} lbm/s)")
print(f"GG FUEL MDOT:       {mdot_gg_fu:.3f} kg/s ({mdot_gg_fu*2.20462:.3f} lbm/s)")
print(f"GG OX MDOT:         {mdot_gg_ox:.3f} kg/s ({mdot_gg_ox*2.20462:.3f} lbm/s)")
print("")
print(f"SHAFT POWER:        {shaft_work:.2f} kW   ({shaft_work*1.34102:.2f} hp)") 
print("--------------------------- END OF OUTPUT ---------------------------")
print("")