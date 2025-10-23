from cfit.fitness.neo_quality.CARNeoantigenQuality import CARNeoantigenQuality

import numpy as np

class MHCMetNeoantigenQuality(CARNeoantigenQuality):


    ##############PARAMETERS###################
    kon_diff = 1e-4  ##<-in nanomolar (1e4*1e-9)
    kstep = 1/(1.5*60)
    kload = 1/(30*60)
    rho0 = 1e3
    xm = 1e5/6 #1e5 divided by 6 different alleles
    kout = 1e-5
    kin = 1e-5
    #################END####################


    def __init__(self, iedbfasta="", alndir="", matrix="blosum62",
                 ep_dist_model_name="all_tcr_all_combos_model"):
        '''

        :param iedbfasta: str
            path to the IEDB fasta file

        :param alndir: str
            path to the alignment directory, neoantigens/*

        :param matrix: str

        :param ep_dist_model_name: str

        '''
        CARNeoantigenQuality.__init__(self, iedbfasta=iedbfasta, alndir=alndir, matrix=matrix, ep_dist_model_name=ep_dist_model_name)



    def y_pm(self, kd, kon_diff, xm, kstep, kload, rho0, kin, kout):
        '''
        :param kd: float
            xxx
        :param kon_diff: float
            xxx
        :param xm: float
            xxx
        :param kstep: float
            xxx
        :param kload: float
            xxx
        :param rho0: float
            xxx
        :param kin: float
            xxx
        :param kout: float
            xxx
        :return float
        '''

        koff = kd*kon_diff ##From K_D(nM) to k_off (1/s)
        V_er = 2.5*((4/3)*np.pi*(5e-5)**3)/10 #This compute the volume of the ER (radius in dm)
        p1 = 1/(1 + koff/kstep) #Step 1: proofreading intra ER
        p2 = 1/(kload + koff) #Step 2: proofreading extra ER
        M = (xm/(V_er*6e23))*1e9 #Concentration of MHC inside the ER (now it's in nM)
        kon_eff = self.bivalue_kon_eff(kin) #Effective association rate intra ER
        p3 = (rho0*kin*xm*kon_eff)/(kout + (M*kon_eff)/(1+koff/kstep)) #contribution from intra ER peptide density
        return p1*p2*p3

    #This function gives value of the effective association rate based on intra-cellular dynamics. Only two regimes are considered
    def bivalue_kon_eff(self, kin):
        if kin ==1:
            kon_eff = 1e-9
        if kin == 1e-5:
            kon_eff = 1e-6
        return kon_eff

    #TODO:  implement this
    # step 1: neoantigen quality == probability of presentation
    # step 2: add other compoenents from CAR model
    def compute_neoantigen_sample_quality(self, neo, sample, kdthr=None,
                                          kon_diff=0, xm=1e5/6, kstep=0, kload=0, rho0=0, kin=0, kout=0):
        '''

        Compute quality of a neoantigen in a sample.

        :param neo: cfit.tree.mutation.Neoantigen

        :param sample: cfit.patient.Sample

        :param a: float
            shift parameter of the R term

        :param k: float
            slope component of the R term

        :param w: float
            relative weight of logC term [ w*log C + (1-w)*log A ]

        :param kdthr: float
            hard threshold on the dissociation constant

        :param include_R: bool
            whether to include R: if false (*)*R model is used

        :param just_R: bool
            whether to include only R: if true R model is used

        :return: float
            neoantigen quality

        '''


        #MHCMetNeoantigenQuality.kin  - access global variables


        ypm_val = self.y_pm(neo.kD, kon_diff=kon_diff, xm=xm, kstep=kstep, kload=kload, rho0=rho0,
                            kin=kin, kout=kout)
        quality = ypm_val

        if kdthr is not None:
            if neo.kD > kdthr:
                quality = 0.0

        return quality

