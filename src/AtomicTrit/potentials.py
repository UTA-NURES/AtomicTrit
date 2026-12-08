# ================================================================================
# the various potentials that can be used in the subsequent calculations.
# ================================================================================

import numpy as np
import pandas as pd
import os
from functools import lru_cache
from scipy.interpolate import interp1d, Akima1DInterpolator, CubicSpline, CubicHermiteSpline
from AtomicTrit.constants import *
from AtomicTrit import _lili_data

path=os.path.dirname(os.path.abspath(__file__))


#=====================================
# Composites
#=====================================

bohr = BohrInAng/hcInEVAngstrom

#Read a potential from the file
def ReadPotential(path):
    dat=np.genfromtxt(path, delimiter=',', skip_header=1)
    interp = interp1d(dat[:, 0]*bohr, (dat[:, 1]+1)*HartreeInEV, kind='cubic', bounds_error=False,fill_value='extrapolate')
    return interp

# Stitch together N potentials, separated at points demarcated as "splits"
def CompositePotential(R,Potentials,Splits):
    return (sum([((Splits[i]<=R) * (R<Splits[i+1]))*Potentials[i](R) for i in range(0,len(Splits)-1)]))

# Extend any potential to large distance with an R^-6 term
def VanDerWaalsExtension(R,Potential, split):
    return (R<=split)* Potential(R) + (R>split)*Potential(split)*(split/R)**6

def HFD(Rho):
    R = Rho * hcInEVAngstrom / BohrInAng
    return (-6.5/R**6-124/R**8-3285/R**10)

# Extend any potential to large distance with an R^-6 term
def HFDExtension(R,Potential, split):
    return (R<=split)* Potential(R) + (R>split)*Potential(split)/HFD(split)*HFD(R)

# Read these files
SingletFiles =   ['Singlet_Kolos1965.csv',
                 'Singlet_Kolos1974.csv',
                 'Singlet_Kolos1975.csv',
                 'Singlet_Wolniewicz1993.csv',
                 'Singlet_Jamieson2000.csv']

TripletFiles =   ['Triplet_Kolos1965.csv',
                 'Triplet_Kolos1974.csv',
                 'Triplet_Jamieson2000.csv']


# Fill these dictionaries with interpolators
SingletInterps={}
TripletInterps={}
for i in range(0,len(SingletFiles)):
    SingletInterps[SingletFiles[i]]=ReadPotential(path+"/InputData/"+SingletFiles[i])

for i in range(0,len(TripletFiles)):
    TripletInterps[TripletFiles[i]]=ReadPotential(path+"/InputData/"+TripletFiles[i])


#===========================
# Kolos Potentials
#===========================

#The Journal of Chemical Physics. 1965 Oct 1;43(7):2429-41.
def Kolos_Singlet1_VDW(R):
    return VanDerWaalsExtension(R,SingletInterps['Singlet_Kolos1965.csv'],9.5*bohr)

def Kolos_Triplet1_HFD(R):
    return HFDExtension(R,TripletInterps['Triplet_Kolos1965.csv'],9.5*bohr)

#Kolos 1974, Chemical Physics Letters.  Volume 24, Issue 4, 15 February 1974, Pages 457-460
def Kolos_Singlet2(R):
    return CompositePotential(R, [SingletInterps['Singlet_Kolos1965.csv'], SingletInterps['Singlet_Kolos1974.csv']], [0, 6.0 * bohr, 1e6])

def Kolos_Singlet2_VDW(R):
    return VanDerWaalsExtension(R,Kolos_Singlet2,11.5*bohr)

def Kolos_Triplet2(R):
    return CompositePotential(R, [TripletInterps['Triplet_Kolos1965.csv'], TripletInterps['Triplet_Kolos1974.csv']], [0, 6.0 * bohr, 1e6])

def Kolos_Triplet2_HFD(R):
    return HFDExtension(R,Kolos_Triplet2,11.5*bohr)




#==========================
# Wolniewicz potentials
#==========================

def Wolniewicz_Singlet(R):
    return (SingletInterps['Singlet_Wolniewicz1993.csv'](R))

def Wolniewicz_Singlet_VDW(R):
    return (VanDerWaalsExtension(R,Wolniewicz_Singlet,12*bohr))

#==========================
# Jamieson Potentials
#==========================
# from Physical Review A. 2000 Mar 6;61(4):042705.

def Jamieson_Singlet(R):
    return CompositePotential(R, [SingletInterps['Singlet_Kolos1965.csv'], SingletInterps['Singlet_Jamieson2000.csv']], [0, 1.5 * bohr, 1e6])

def Jamieson_Triplet(R):
    return CompositePotential(R, [TripletInterps['Triplet_Kolos1965.csv'], TripletInterps['Triplet_Jamieson2000.csv']], [0, 1.5 * bohr, 1e6])

def Jamieson_Singlet_VDW(R):
    return VanDerWaalsExtension(R,Jamieson_Singlet,20*bohr)

def Jamieson_Triplet_HFD(R):
    return HFDExtension(R,Jamieson_Triplet,20*bohr)

def Jamieson_Triplet_VDW(R):
    return VanDerWaalsExtension(R,Jamieson_Triplet,20*bohr)


# ==========================================
#For illustration only -
# radial dependence of the dipole potential
#===========================================

# From Stoof et al, Physical Review B 38.7 (1988): 4688.
def DipoleRadialPart(rho):
    muel = np.sqrt(4 * np.pi * finestructure) / (2 * meeV)
    return muel**2/(4*np.pi*rho**3)*(4*np.pi/5)



#=====================================
# Silvera potentials in analytic form
#=====================================

# From European Scientific Journal. 2012 Oct 1;8(24).
#  Based on Silvera modified by Fried and Etters,
def Silvera_Triplet(Rho):
    rmin=4.16
    x = Rho * hcInEVAngstrom / rmin
    D = 1.28
    F=(x>D)+(x<D)*np.exp(-(D/x-1)**2)
    return 6.46 * K2eV * (4.889e4*np.exp(0.0968-8.6403*x-2.427*x**2)-(1.365/x**6+0.425/x**8+0.183/x**10)*F)

# From Reviews of Modern Physics, 52(2), p.393. and Progress in Low Temperature Physics. 1986 Jan 1;10:139-370.
def Silvera_Triplet2(Rho):
    R = Rho * hcInEVAngstrom / BohrInAng
    P = np.exp(0.09678-1.10173*R-0.03945*R**2)+np.exp(-(10.0378/R-1)**2)*(-6.5/R**6-124/R**8-3285/R**10)
    return P * HartreeInEV


# From Reviews of Modern Physics, 52(2), p.393.
def Silvera_J(Rho):
    R = Rho * hcInEVAngstrom / BohrInAng
    P = np.exp(-.288-.275*R-.176*R**2+.0068*R**3)
    return P * HartreeInEV

# From Reviews of Modern Physics, 52(2), p.393
# Note - Silvera says this is not an accurate representation, use with extreme caution
def Silvera_Singlet(R):
    return Silvera_Triplet(R) - Silvera_J(R)

#==========================
# The adiabatic correction
#==========================

# Adiabatic correction from  Journal of Molecular Spectroscopy. 1990 Oct 1;143(2):237-50.
def ReadAdiabaticCorrection(file):
    dat_Adiabatic = pd.read_csv(file)
    Hvals = np.array(dat_Adiabatic.Hprime)
    DVals = np.array(dat_Adiabatic.D)
    Corr = ((Hvals[0:-1] - Hvals[-1]) / (DVals[0:-1] - DVals[-1]))
    CorrInterp = interp1d(dat_Adiabatic.R[0:-1] * BohrInAng / hcInEVAngstrom, Corr, bounds_error=False, kind='linear',
                          fill_value=(Corr[0], Corr[-1]))
    return CorrInterp

TripletCorrection=ReadAdiabaticCorrection(path + "/InputData/AdiabaticTripletCorrection_Kolos1990.csv")
SingletCorrection=ReadAdiabaticCorrection(path + "/InputData/AdiabaticSingletCorrection_Wolniewicz1993.csv")

def ApplyCorrection(R, Potential, Correction, scale):
    return Potential(R)*(1+scale*Correction(R))


# ==========================================
# With adiabatic corrections
#===========================================


# Kolos has no adiabatic correction, so we apply with scale +1/3 for T and +1 for H
def Kolos_Triplet2_HFD_T(R):
    return ApplyCorrection(R,Kolos_Triplet2_HFD,TripletCorrection,+1/3)
def Kolos_Singlet2_VDW_T(R):
    return ApplyCorrection(R,Kolos_Singlet2_VDW,SingletCorrection,+1/3)
def Kolos_Triplet2_HFD_H(R):
    return ApplyCorrection(R,Kolos_Triplet2_HFD,TripletCorrection,+1)
def Kolos_Singlet2_VDW_H(R):
    return ApplyCorrection(R,Kolos_Singlet2_VDW,SingletCorrection,+1)
def Kolos_Triplet1_HFD_T(R):
    return ApplyCorrection(R,Kolos_Triplet1_HFD,TripletCorrection,+1/3)
def Kolos_Singlet1_VDW_T(R):
    return ApplyCorrection(R,Kolos_Singlet1_VDW,SingletCorrection,+1/3)
def Kolos_Triplet1_HFD_H(R):
    return ApplyCorrection(R,Kolos_Triplet1_HFD,TripletCorrection,+1)
def Kolos_Singlet1_VDW_H(R):
    return ApplyCorrection(R,Kolos_Singlet1_VDW,SingletCorrection,+1)

# Jamieson and Wolniewicz both have the H correction, so we scale -2/3 for T and not for H
def Jamieson_Triplet_HFD_T(R):
    return ApplyCorrection(R,Jamieson_Triplet_HFD,TripletCorrection,-2/3)

def Jamieson_Singlet_VDW_T(R):
    return ApplyCorrection(R,Jamieson_Singlet_VDW,SingletCorrection,-2/3)
def Wolniewicz_Singlet_VDW_T(R):
    return ApplyCorrection(R,Wolniewicz_Singlet_VDW,SingletCorrection,-2/3)
def Jamieson_Triplet_HFD_H(R):
    return ApplyCorrection(R,Jamieson_Triplet_HFD,TripletCorrection,0)
def Jamieson_Singlet_VDW_H(R):
    return ApplyCorrection(R,Jamieson_Singlet_VDW,SingletCorrection,0)
def Wolniewicz_Singlet_VDW_H(R):
    return ApplyCorrection(R,Wolniewicz_Singlet_VDW,SingletCorrection,0)



# As far as we can tell, Silvera does not have the correction.
def Silvera_Triplet_T(R):
    return ApplyCorrection(R, Silvera_Triplet, TripletCorrection, +1 / 3)
def Silvera_Triplet2_T(R):
    return ApplyCorrection(R, Silvera_Triplet2, TripletCorrection, +1 / 3)
def Silvera_Triplet_H(R):
    return ApplyCorrection(R, Silvera_Triplet, TripletCorrection, +1)
def Silvera_Triplet2_H(R):
    return ApplyCorrection(R, Silvera_Triplet2, TripletCorrection, +1)



# ==========================================
# Compilation of useful potentials
#===========================================

Triplets = {#"Kolos 65":Kolos_Triplet1_HFD,
            "Kolos 74":Kolos_Triplet2_HFD,
            "Silvera":Silvera_Triplet,
            #"Silvera2":Silvera_Triplet2,
            "Jamieson":Jamieson_Triplet_HFD}

Singlets = {#"Kolos 65":Kolos_Singlet1_HFD,
            "Kolos 74":Kolos_Singlet2_VDW,
            #"Silvera":Silvera_Singlet,
            "Wolniewicz":Wolniewicz_Singlet_VDW,
            "Jamieson":Jamieson_Singlet_VDW}

TripletsT = {#"Kolos 65":Kolos_Triplet1_HFD_T,
            "Kolos 74":Kolos_Triplet2_HFD_T,
            "Silvera":Silvera_Triplet_T,
            "Jamieson":Jamieson_Triplet_HFD_T}

SingletsT = {#"Kolos 65":Kolos_Singlet1_HFD_T,
            "Kolos 74":Kolos_Singlet2_VDW_T,
            "Wolniewicz":Wolniewicz_Singlet_VDW_T,
            "Jamieson":Jamieson_Singlet_VDW_T}

TripletsH = {#"Kolos 65":Kolos_Triplet1_HFD_H,
            "Kolos 74":Kolos_Triplet2_HFD_H,
            "Silvera":Silvera_Triplet_H,
            "Jamieson":Jamieson_Triplet_HFD_H}

SingletsH = {#"Kolos 65":Kolos_Singlet1_HFD_H,
            "Kolos 74":Kolos_Singlet2_VDW_H,
            "Wolniewicz":Wolniewicz_Singlet_VDW_H,
            "Jamieson":Jamieson_Singlet_VDW_H}


#==============================================
# Jochemsen Potentials (R2) in an analytic form
#==============================================
# Canadian Journal of Physics, 62(8), 751–759

def R2(Rho):
    # R2 presented in atomic units.
    # Variables Rho convert to Bohr, while energy to eV.
    R = np.asarray(Rho) / BohrInEV
    V = np.zeros_like(Rho)

    A       = 2.5725              # Hartree
    R0      = 6.0471              # Bohr
    Alpha   = 1.7902              # Bohr ^-1
    A0      = A*np.exp(-R0*Alpha) # Hartree
    Epsilon = 2.20496e-5          # Hartree
    R1      = 8.21763             # Bohr
    C6      = 2.8187              # Hartree / Bohr^3
    C8      = 41.7257             # Hartree / Bohr^8
    C10     = 865.7844            # Hartree / Bohr^10

    # Masks
    mask1 = R <= R0
    mask2 = (R > R0) & (R <= R1)
    mask3 = R > R1

    # Region 1: exponential repulsion
    V[mask1] = A*np.exp(-Alpha*R[mask1]) - A0

    # Region 2: Lennard-Jones-like mid region
    V[mask2] = 4*Epsilon*((R0/R[mask2])**12 - (R0/R[mask2])**6)

    # Region 3: long-range attractive tail
    V[mask3] = -(C6/R[mask3]**6 + C8/R[mask3]**8 + C10/R[mask3]**10)

    return V * HartreeInEV

#==============================================
# Scoles Potentials (HFD-B) in an analytic form
#==============================================
# Canadian Journal of Physics, 62(8), 751–759

def HFD_B(R):
    # HFD-B presented in atomic units.
    # Variables Rho convert to Bohr, while energy to eV.
    R = R/ BohrInEV
    def V_SCF(R):
        alpha = 2.1829 # Bohr ^ -1
        beta  = 1.9
        A     = 1.2712 # Hartree / Bohr ^ beta
        return A*R**beta * np.exp(-alpha * R)

    def g(R, _n):
        rho = 1.1696 # Bohr ^ -1
        return np.power(1 - np.exp(-2.1 * rho *R/_n - 0.109 * rho**2 *R**2/np.sqrt(_n)), _n)

    def f(R):
        rho = 1.1696 # Bohr ^ -1
        return 1 - np.power(rho * R, 1.68  ) * np.exp(-0.78 * rho * R)

    def V_CORR(R):
        C6   = 0.061922613 * 45.536241158
        C8   = 0.25702478  * 162.608373042
        C10  = 1.4894502   * 580.668986083
        C12  = 12.388198   * 2073.549258817
        C14  = 144.0574    * 7404.574089179
        summ = C6/(R**6)* g(R, 6) + C8/(R**8)* g(R, 8) + C10/(R**10)* g(R, 10) + C12/(R**12)* g(R, 12) +C14/(R**14)* g(R, 14)
        return -f(R) * summ

    return (V_SCF(R) + V_CORR(R)) * HartreeInEV


#==============================================
# Meyer Frommhold potentials
#==============================================
#
# W. Meyer and L. Frommhold, Theoretica chimica acta 88, 201 (1994)
# H. Chung and A. Dalgarno, Phys. Rev. A 66, 012712 (2002)
#

datLongMF   = pd.read_csv(path+"/InputData/HeH_MeyerFromhold.csv")
datShortMF  = pd.read_csv(path+"/InputData/HeH_ShortCorrection.csv")

interpMF    = interp1d(datLongMF.R*bohr,datLongMF.Total*HartreeInEV*1e-6, kind='cubic', bounds_error=False,fill_value='extrapolate')
interpShort = interp1d(datShortMF.R*bohr,datShortMF.Modified*HartreeInEV*1e-6, kind='cubic', bounds_error=False,fill_value='extrapolate')

def ExtendedMF(R):
    return VanDerWaalsExtension(R,interpMF,15*bohr)

def ModifiedMF(R):
    return CompositePotential(R, [interpShort, ExtendedMF], [0, 6.0 * bohr, 1e6])


#==============================================
# Compilation of H-He potentials                                                                                                   
#==============================================

HeHPotentials = {"MeyerFrommhold": ExtendedMF,
                 "ModifiedMF"    : ModifiedMF,
                 "HFD_B"         : HFD_B,
                 "R2"            : R2}




#==============================================
# Makrides Li-He potentials
#==============================================
#
# C. Makrides et al., Phys. Rev. A 101, 012702 (2020)
# U. Kleinekathöfer, M. Lewerenz, and M. Mladenovic, Phys. Rev. Lett. 83, 4717 (1999)
# V. Staemmler, Z. Phys. D 39, 121 (1997)
# E. Czuchaj, F. Rebentrost, H. Stoll, and H. Preuss, Chem. Phys. 196, 37 (1995)
# J. Jiang, Y. Mitroy, J. Cheng, and M. Bromley, ADNDT 101, 158 (2015)
#

# Li-He functions take Rho in eV^-1 and return energy in eV.
# The CC data are in cm^-1; the Czuchaj and Staemmler data are in Hartree.

# Makrides Table I: R/a0, CC-TZ, CC-QZ, CC-5Z, and CC-Infinity.
datMakrides = np.genfromtxt(
    path + "/InputData/LiHe_Makrides.csv", delimiter=","
)

# Czuchaj SCF data for the short-range part of the CSD potential.
datCzuchaj = np.genfromtxt(
    path + "/InputData/LiHe_Czuchaj.csv", delimiter=","
)

# Staemmler CEPA data for the intermediate-range part of CSD.
datStaemmler = np.genfromtxt(
    path + "/InputData/LiHe.csv", delimiter=","
)

LiHeC6 = 22.535
LiHeC8 = 1084.2
LiHeC10 = 72665.0

def LiHeDispersion(Rho):
    R = np.asarray(Rho) / BohrInEV
    return -(LiHeC6 / R**6 + LiHeC8 / R**8 + LiHeC10 / R**10) * HartreeInEV


# Add dispersion points for a smooth connection to the common long-range tail.
LiHeRLong = np.array([20.0, 21.0, 22.0, 24.0])
LiHeVLong = LiHeDispersion(LiHeRLong * BohrInEV)
LiHeRCC = np.concatenate([datMakrides[:, 0], LiHeRLong]) * BohrInEV
LiHeVCC = np.vstack([
    datMakrides[:, 1:] * cmm1_in_eV,
    np.column_stack([LiHeVLong] * 4),
])

LiHeCCInterps = [
    Akima1DInterpolator(LiHeRCC, LiHeVCC[:, i], extrapolate=True)
    for i in range(4)
]

def LiHeCC(Rho, index):
    Rho = np.asarray(Rho)
    split = 20.0 * BohrInEV
    return np.where(
        Rho <= split,
        LiHeCCInterps[index](Rho),
        LiHeDispersion(Rho),
    )

def Makrides_TZ(Rho):
    return LiHeCC(Rho, 0)

def Makrides_QZ(Rho):
    return LiHeCC(Rho, 1)

def Makrides_5Z(Rho):
    return LiHeCC(Rho, 2)

def Makrides_Infinity(Rho):
    return LiHeCC(Rho, 3)


# CSD combines Czuchaj SCF data for 3-8 a0, Staemmler CEPA data for 8-20 a0,
# and the same analytical dispersion tail used by Makrides.
LiHeRCSD = np.concatenate([
    datCzuchaj[:, 0],
    datStaemmler[datStaemmler[:, 0] < 20.0, 0],
    LiHeRLong,
]) * BohrInEV

LiHeVCSD = np.concatenate([
    datCzuchaj[:, 1] * HartreeInEV,
    datStaemmler[datStaemmler[:, 0] < 20.0, 1] * HartreeInEV,
    LiHeVLong,
])

# The source CSD points are unevenly spaced and have a large 8--9 a0 gap.
# A natural cubic interpolant can overshoot between those points, producing
# visible non-source wiggles in presentation plots. Akima preserves the
# tabulated values while avoiding that cubic overshoot. The source data and
# analytic tail are unchanged; this is only the documented interpolation
# choice for the CSD representation.
LiHeCSDInterp = Akima1DInterpolator(
    LiHeRCSD,
    LiHeVCSD,
    extrapolate=True,
)

def CSD(Rho):
    Rho = np.asarray(Rho)
    split = 20.0 * BohrInEV
    return np.where(
        Rho <= split,
        LiHeCSDInterp(Rho),
        LiHeDispersion(Rho),
    )


# Kleinekathöfer-Tang-Toennies-Yiu analytical potential.
# [A,b1,b2,C6,C8,C10,C12,C14,C16], all in atomic units.
KTTYCoefficients = np.zeros(9)
KTTYCoefficients[:6] = [
    2.430857, 1.04911, 0.00381298, 22.507, 1083.2, 72602.1
]

for i in range(6,9):
    KTTYCoefficients[i] = (
        (KTTYCoefficients[i-1]/KTTYCoefficients[i-2])**3
        * KTTYCoefficients[i-3]
    )

def TangToenniesDamping(order, x):
    damping_sum = np.zeros_like(x)
    term = np.ones_like(x)

    for k in range(order + 1):
        if k > 0:
            term = term * x / k
        damping_sum = damping_sum + term

    return 1.0 - np.exp(-x) * damping_sum

def KTTY(Rho):
    R = np.asarray(Rho) / BohrInEV
    repulsive = KTTYCoefficients[0]*np.exp(
        -KTTYCoefficients[1]*R-KTTYCoefficients[2]*R**2
    )

    x = (KTTYCoefficients[1] + 2 * KTTYCoefficients[2] * R) * R
    attractive = np.zeros_like(R)

    for i, order in enumerate([6, 8, 10, 12, 14, 16]):
        attractive = attractive + TangToenniesDamping(order, x) * (
            KTTYCoefficients[i + 3] / R**order
        )

    return (repulsive - attractive) * HartreeInEV


LiHePotentials = {"CC-TZ"       : Makrides_TZ,
                  "CC-QZ"       : Makrides_QZ,
                  "CC-5Z"       : Makrides_5Z,
                  "CC-Infinity" : Makrides_Infinity,
                  "CSD"         : CSD,
                  "KTTY"        : KTTY}


#=====================================
# Li-Li potentials
#=====================================
# Li-Li functions use AtomicTrit's convention: rho in eV^-1 and V in eV.
_LiBohrAng = 0.529177210903
_LiC6, _LiC8, _LiC10 = 1393.39, 83425.8, 7372100.0
_LiExchange = (0.01288, 2.179, 1.259)
_LiCalibratedDe = {"18a0": 333.7117460971, "20a0": 333.720748163294}


@lru_cache(maxsize=1)
def _LiLi2013MLRParameters():
    """Read the Semczuk et al. 2013 triplet MLR parameters.

    The stored long-range coefficients are in cm^-1 Angstrom^n and the
    beta coefficients are dimensionless.  This is a separate analytic model
    from the source-spline/Hermite reconstructions above.
    """
    data_path = os.path.join(path, "InputData", "LiLi_2013_MLR.csv")
    table = pd.read_csv(data_path)
    rows = table[table["state"].eq("a_3Sigma_u_plus")]
    if rows.empty:
        raise ValueError("2013 LiLi MLR triplet parameters are missing")
    values = dict(zip(rows["parameter"], rows["value"]))
    beta = sorted(
        ((int(name[4:]), value) for name, value in values.items()
         if name.startswith("beta")),
        key=lambda item: item[0])
    values["beta_coefficients"] = tuple(value for _, value in beta)
    return values


def _LiLi_MLR_Douketis_damping(R_A, m, rho_atom=0.54):
    """Modified Douketis damping from Dattani--Le Roy Eq. (DSdamp).

    The published triplet model uses s=-1, b_ds(-1)=3.30 and
    c_ds(-1)=0.423.
    """
    b_ds = 3.30
    c_ds = 0.423
    x = rho_atom * np.asarray(R_A, dtype=float)
    return (1.0 - np.exp(-b_ds*x/m - c_ds*x**2/np.sqrt(m)))**(m + 1)


def _LiLi_Triplet_MLR2013(rho, damped=True):
    """2013 Semczuk et al. analytic triplet MLR potential.

    Input ``rho`` follows AtomicTrit convention (eV^-1); the returned value
    is in eV.  With ``damped=True`` this is the published
    MLR_5,3^8.0(3)-d form.  The undamped form is retained for a controlled
    comparison.  Isotope effects enter through the reduced mass only.
    """
    pars = _LiLi2013MLRParameters()
    R_a0 = np.asarray(rho, dtype=float) / BohrInEV
    R_A = R_a0 * _LiBohrAng
    De = float(pars["De"])
    Re = float(pars["re"])
    Rref = float(pars["Rref"])
    p = int(pars["p"])
    q = int(pars["q"])
    C6 = float(pars["C6"])
    C8 = float(pars["C8"])
    C10 = float(pars["C10"])

    def u_lr(R):
        if damped:
            return (_LiLi_MLR_Douketis_damping(R, 6, pars["rho"])*C6/R**6
                    + _LiLi_MLR_Douketis_damping(R, 8, pars["rho"])*C8/R**8
                    + _LiLi_MLR_Douketis_damping(R, 10, pars["rho"])*C10/R**10)
        return C6/R**6 + C8/R**8 + C10/R**10

    u_re = u_lr(Re)
    beta_inf = np.log(2.0*De/u_re)
    # Semczuk et al. Eq. (4): the reference-coordinate p variable controls
    # the interpolation to beta_infinity, while the q variable is used in
    # the beta polynomial.  These are not interchangeable with y_p^Re from
    # Eq. (3).  Keeping the three coordinates explicit avoids silently
    # changing the published MLR model.
    y_eq = (R_A**p - Re**p)/(R_A**p + Re**p)
    y_ref_p = (R_A**p - Rref**p)/(R_A**p + Rref**p)
    y_ref_q = (R_A**q - Rref**q)/(R_A**q + Rref**q)
    beta_poly = np.zeros_like(R_A, dtype=float)
    for i, coefficient in enumerate(pars["beta_coefficients"]):
        beta_poly += float(coefficient) * y_ref_q**i
    beta = y_ref_p*beta_inf + (1.0-y_ref_p)*beta_poly
    u = u_lr(R_A)
    V_cm1 = De*(1.0 - (u/u_re)*np.exp(-beta*y_eq))**2 - De
    out = V_cm1 * cmm1_in_eV
    return out.item() if np.ndim(rho) == 0 else out


def LiLi_Triplet_MLR2013(rho):
    """Published damped 2013 Semczuk triplet MLR potential.

    The damping prescription is the Dattani--Le Roy modified Douketis form
    used for the a-state model in the 2013 analysis.
    """
    return _LiLi_Triplet_MLR2013(rho, damped=True)


def LiLi_Triplet_MLR2013_Undamped(rho):
    """Undamped control version of the 2013 triplet MLR potential."""
    return _LiLi_Triplet_MLR2013(rho, damped=False)


@lru_cache(maxsize=1)
def _LiLi2013ExcitedMLRParameters():
    table = pd.read_csv(os.path.join(path, "InputData", "LiLi_2013_MLR.csv"))
    rows = table[table["state"].eq("c_1_3Sigma_g_plus")]
    if rows.empty:
        raise ValueError("2013 LiLi excited-state MLR parameters are missing")
    values = dict(zip(rows["parameter"], rows["value"]))
    beta = sorted(
        ((int(name[6:]), value) for name, value in values.items()
         if name.startswith("c_beta")), key=lambda item: item[0])
    values["beta_coefficients"] = tuple(value for _, value in beta)
    return values


def LiLi_Excited_MLR2013(rho):
    """2013 analytic MLR model for the excited 1^3Sigma_g+ state.

    This is the undamped MLR_6,2^4.8(9) model from Semczuk et al. Table 7.
    It is included to reproduce the photoassociation spectroscopy, not as an
    atom-atom ground-state scattering potential.
    """
    pars = _LiLi2013ExcitedMLRParameters()
    R_a0 = np.asarray(rho, dtype=float) / BohrInEV
    R_A = R_a0 * _LiBohrAng
    De = float(pars["c_De"])
    Re = float(pars["c_re"])
    Rref = float(pars["c_Rref"])
    p = int(pars["c_p"])
    q = int(pars["c_q"])
    C3, C6, C8 = (float(pars[key]) for key in ("c_C3", "c_C6", "c_C8"))

    def u_lr(R):
        return C3/R**3 + C6/R**6 + C8/R**8

    u_re = u_lr(Re)
    beta_inf = np.log(2.0*De/u_re)
    y_eq = (R_A**p - Re**p)/(R_A**p + Re**p)
    y_ref_p = (R_A**p - Rref**p)/(R_A**p + Rref**p)
    y_ref_q = (R_A**q - Rref**q)/(R_A**q + Rref**q)
    beta_poly = np.zeros_like(R_A, dtype=float)
    for i, coefficient in enumerate(pars["beta_coefficients"]):
        beta_poly += float(coefficient) * y_ref_q**i
    beta = y_ref_p*beta_inf + (1.0-y_ref_p)*beta_poly
    V_cm1 = De*(1.0 - (u_lr(R_A)/u_re)*np.exp(-beta*y_eq))**2 - De
    out = V_cm1*cmm1_in_eV
    return out.item() if np.ndim(rho) == 0 else out


def _LiTail(R, exchange_sign=1):
    R = np.asarray(R, dtype=float)
    dispersion = -(_LiC6/R**6 + _LiC8/R**8 + _LiC10/R**10)
    A, n, b = _LiExchange
    exchange = A * R**n * np.exp(-b*R)
    return (dispersion + exchange_sign*exchange) * HartreeInEV


def _LiTailDerivative(R, exchange_sign=1):
    R = np.asarray(R, dtype=float)
    dispersion = 6*_LiC6/R**7 + 8*_LiC8/R**9 + 10*_LiC10/R**11
    A, n, b = _LiExchange
    exchange = A * R**n * np.exp(-b*R) * (n/R - b)
    return (dispersion + exchange_sign*exchange) * HartreeInEV


def _LiTripletSourcePoints(de_cm1, wall):
    points = []
    for R, V in zip(np.arange(3., 6.01, .5),
                    _lili_data.TRIPLET_WALLS[wall]):
        points.append((R, V*HartreeInEV))
    for _, energy, Rminus, Rplus in _lili_data.triplet_rkr():
        V = (energy-de_cm1)*cmm1_in_eV
        points.extend(((Rminus/_LiBohrAng, V), (Rplus/_LiBohrAng, V)))
    points.append((4.188727/_LiBohrAng, -de_cm1*cmm1_in_eV))
    return np.asarray(sorted(points), dtype=float)


def LiLiTripletSourcePoints(de_cm1=333.74, wall="OK-OVC"):
    """Return Li-Li triplet source points as ``(R [a0], V [eV])``."""
    if wall not in _lili_data.TRIPLET_WALLS:
        raise ValueError("unknown Li-Li inner-wall column: %s" % wall)
    return _LiTripletSourcePoints(de_cm1, wall)


def _LiPotential(rho, points, tail_start, exchange_sign):
    R = np.asarray(rho, dtype=float)/BohrInEV
    x, y = points[:, 0], points[:, 1]
    spline = CubicSpline(x, y, bc_type="natural", extrapolate=False)
    source_end = x[-1]
    if tail_start <= source_end:
        raise ValueError("Li-Li tail attachment must exceed source endpoint")
    bridge = CubicHermiteSpline(
        [source_end, tail_start],
        [y[-1], _LiTail(tail_start, exchange_sign)],
        [spline(source_end, 1), _LiTailDerivative(tail_start, exchange_sign)],
    )
    R = np.atleast_1d(R)
    source = R <= source_end
    bridge_region = (R > source_end) & (R <= tail_start)
    V = np.empty_like(R)
    V[source] = spline(R[source])
    V[bridge_region] = bridge(R[bridge_region])
    V[~(source | bridge_region)] = _LiTail(R[~(source | bridge_region)], exchange_sign)
    return V[0].item() if np.ndim(rho) == 0 else V


def _LiTriplet(rho, de_cm1, tail_start):
    return _LiPotential(rho, _LiTripletSourcePoints(de_cm1, "OK-OVC"),
                        tail_start, +1)


def LiLi_Triplet_18a0(rho):
    return _LiTriplet(rho, _LiCalibratedDe["18a0"], 18.)


def LiLi_Triplet_20a0(rho):
    return _LiTriplet(rho, _LiCalibratedDe["20a0"], 20.)


def LiLi_Triplet_Nominal(rho):
    return _LiTriplet(rho, 333.74, 20.)


# Historical Cote--Dalgarno--Jamieson 7Li triplet reconstructions.  These are
# kept separate from the updated Li6-source-data variants above.
_CoteC6, _CoteC8, _CoteC10 = 1388.0, 83230.0, 7348000.0
_CoteDe = 333.396
# Historical OK--OVC short-range wall used by the validated Côté comparison.
# The tabulated values are Hartree; the public potential API returns eV.
_CoteWallR = np.arange(3.0, 6.01, 0.5)
_CoteWallV_Eh = np.array([
    0.105985, 0.065544, 0.038288, 0.021133,
    0.010850, 0.004920, 0.001637,
])


def _CoteTail(R):
    R = np.asarray(R, dtype=float)
    J = 0.01288 * R**2.179 * np.exp(-1.259 * R)
    # Dispersion and exchange are tabulated in atomic units; convert the
    # returned potential to the eV convention used by AtomicTrit.
    return HartreeInEV * (-(
        _CoteC6/R**6 + _CoteC8/R**8 + _CoteC10/R**10) + J)


def _CoteTailDerivative(R):
    R = np.asarray(R, dtype=float)
    J = 0.01288 * R**2.179 * np.exp(-1.259 * R)
    return HartreeInEV * (6*_CoteC6/R**7 + 8*_CoteC8/R**9
            + 10*_CoteC10/R**11 + J*(2.179/R - 1.259))


@lru_cache(maxsize=1)
def LiLiCote1994SourcePoints():
    """Return the historical 7Li Cote wall/RKR source points in a.u.

    The SMM short-range numbers cited by Cote are not printed in the supplied
    paper.  The stored Regan/KRR wall data are therefore the documented
    fallback used by the historical validation notebook.
    """
    points = list(zip(_CoteWallR, _CoteWallV_Eh * HartreeInEV))
    data_path = os.path.join(path, "InputData")
    rkr = pd.read_csv(os.path.join(data_path, "LiLi_Linton1989.csv"))
    rkr = rkr[rkr["isotope"].eq("7-7")]
    for _, row in rkr.iterrows():
        V = (float(row["G_cm-1"]) - _CoteDe) * cmm1_in_eV
        points.extend([(float(row["Rmin_A"])/_LiBohrAng, V),
                       (float(row["Rmax_A"])/_LiBohrAng, V)])
    points.append((4.1711/_LiBohrAng, -_CoteDe*cmm1_in_eV))
    return np.asarray(sorted(points), dtype=float)


@lru_cache(maxsize=2)
def _CoteEvaluator(analytic_knots=False):
    source = LiLiCote1994SourcePoints()
    x, y = source[:, 0], source[:, 1]
    source_end = x[-1]
    if analytic_knots:
        knots = np.array([18.0, 24.0, 30.0])
        xx = np.r_[x, knots]
        yy = np.r_[y, _CoteTail(knots)]
        order = np.argsort(xx)
        spline = CubicSpline(xx[order], yy[order],
                             bc_type=((2, 0.0),
                                      (1, float(_CoteTailDerivative(30.0)))),
                             extrapolate=False)
        def value(R):
            R = np.asarray(R, dtype=float)
            q = np.atleast_1d(R)
            out = np.where(q <= 30.0, spline(q), _CoteTail(q))
            return float(out[0]) if np.ndim(R) == 0 else out
        return value
    spline = CubicSpline(x, y, bc_type="natural", extrapolate=False)
    bridge = CubicHermiteSpline(
        [source_end, 18.0], [y[-1], float(_CoteTail(18.0))],
        [float(spline(source_end, 1)), float(_CoteTailDerivative(18.0))])
    def value(R):
        R = np.asarray(R, dtype=float)
        q = np.atleast_1d(R)
        out = np.empty_like(q)
        source_region = q <= source_end
        bridge_region = (q > source_end) & (q <= 18.0)
        out[source_region] = spline(q[source_region])
        out[bridge_region] = bridge(q[bridge_region])
        out[~(source_region | bridge_region)] = _CoteTail(q[~(source_region | bridge_region)])
        return float(out[0]) if np.ndim(R) == 0 else out
    return value


def _CotePotential(rho, analytic_knots=False):
    # Public AtomicTrit potential functions receive rho in eV^-1, while the
    # historical source tables and analytic tail use R in a0.
    R = np.asarray(rho, dtype=float) / BohrInEV
    return _CoteEvaluator(bool(analytic_knots))(R)


def LiLi_Cote1994_18a0_Hermite(rho):
    """Historical Cote Li7 reconstruction with a natural-spline/Hermite join."""
    return _CotePotential(rho, analytic_knots=False)


def LiLi_Cote1994_18a0_AnalyticTailKnots(rho):
    """Historical Cote Li7 reconstruction with 18/24/30-a0 tail knots."""
    return _CotePotential(rho, analytic_knots=True)


def LiLiSingletSourcePoints(de_cm1=8516.70):
    """Return corrected Barakat Table 4 and selected inner-wall knots."""
    data_path = os.path.join(path, "InputData")
    table = pd.read_csv(os.path.join(data_path, "LiLi_Barakat1986.csv"))
    points = [(r/_LiBohrAng, (e-de_cm1)*cmm1_in_eV)
              for e, r in zip(table["E_cm-1"], table["R1_A"])]
    points += [(r/_LiBohrAng, (e-de_cm1)*cmm1_in_eV)
               for e, r in zip(table["E_cm-1"], table["R2_A"])]
    short = pd.read_csv(os.path.join(data_path, "LiLi_Cote1994_Table2.csv"))
    short = short[short["state"].eq("singlet")]
    points += list(zip(short["R_a0"], short["V_Eh"]*HartreeInEV))
    points.append((2.673247/_LiBohrAng, -de_cm1*cmm1_in_eV))
    return np.asarray(sorted(points), dtype=float)


def LiLi_Singlet_30a0(rho):
    """Provisional X 1Sigma_g+ reconstruction with a 30-a0 tail bridge."""
    return _LiPotential(rho, LiLiSingletSourcePoints(), 30., -1)


LiLiPotentialMetadata = {
    "18a0_natural_Hermite": {
        "state": "a 3Sigma_u+ triplet", "De_cm-1": _LiCalibratedDe["18a0"],
        "tail_start_a0": 18.0, "wall": "OK-OVC",
        "source": "Zemke--Stwalley Table VI + paper-66 OK-OVC wall",
    },
    "20a0_natural_Hermite": {
        "state": "a 3Sigma_u+ triplet", "De_cm-1": _LiCalibratedDe["20a0"],
        "tail_start_a0": 20.0, "wall": "OK-OVC",
        "source": "Zemke--Stwalley Table VI + paper-66 OK-OVC wall",
    },
    "singlet_30a0_provisional": {
        "state": "X 1Sigma_g+ singlet", "De_cm-1": 8516.70,
        "tail_start_a0": 30.0, "wall": "Konowalow--Olson + SMM",
        "source": "Barakat Table 4 with Cote corrections",
    },
}

LiLiTripletPotentials = {
    "18a0_natural_Hermite": LiLi_Triplet_18a0,
    "20a0_natural_Hermite": LiLi_Triplet_20a0,
    "nominal_20a0_natural_Hermite": LiLi_Triplet_Nominal,
}

LiLiCoteTripletPotentials = {
    "18a0_Hermite": LiLi_Cote1994_18a0_Hermite,
    "18a0_analytic_tail_knots_switch30": LiLi_Cote1994_18a0_AnalyticTailKnots,
}

LiLiSingletPotentials = {"30a0_provisional": LiLi_Singlet_30a0}
