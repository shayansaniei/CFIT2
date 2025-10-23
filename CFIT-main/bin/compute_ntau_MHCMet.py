import json
import os

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import math

from cfit.fitness.ImmuneCloneFitness import ImmuneCloneFitness
from cfit.fitness.DGCloneFitness import DGCloneFitness
from cfit.fitness.neo_quality.MHCMetNeoantigenQuality import MHCMetNeoantigenQuality
from cfit.util.Analysis import Analysis
from cfit.util.Log import Log
from cfit.util.Utils import Utils
from cfit.tree.mutation.Neoantigen import Neoantigen

if __name__ == "__main__":

    '''
    Run as python compute_ntau_MHCMet.py -d <data_directory> -kd_thr 10000
    '''

    parser = Utils.make_cohort_parser()

#    parser.add_argument("-quantile", type=float, default=0.5, help="quantile split for survival analysis")

    parser.add_argument("-just_immune", action='store_true')

    parser.add_argument("-o", "--odir", default=None)

    args = parser.parse_args()


    if args.odir is None:
        odir = os.path.join(args.dir, "ntau_MHCMet_"+args.netMHC)
    else:
        odir = args.odir

    if not os.path.exists(odir):
        os.mkdir(odir)

    anl = Analysis()
    anl.set_MHC_version(args.netMHC)

    if args.mapping is None:
        mappingfile = os.path.join(args.dir, "mapping.json")
    else:
        mappingfile = args.mapping
    with open(mappingfile) as f:
        mappingjs = json.load(f)

    mappingjs = Utils.fill_up_response(mappingjs, OS=36)

    if args.config is None:
        configfile = os.path.join(args.dir, "config.json")
    else:
        configfile = args.config
    with open(configfile) as f:
        configjs = json.load(f)


    vcfdir = os.path.join(args.dir, configjs["vcf_dir"])
    alndir = os.path.join(args.dir, configjs["aln_dir"])
    iedbfasta = None
    if "iedb_file" in configjs:
        iedbfasta = os.path.join(args.dir, configjs["iedb_file"])
    else:
        iedbfasta = os.path.join(alndir, "enemy.fasta")

    Log.logger("Initializing...")
    Log.logger("iedbfasta = "+iedbfasta)

    anl.clonal = 1  # whether to take the trees into account in the analysis, 1 - yes
    anl.ntrees = args.ntrees  # number of top scoring trees

    anl.initialize_config(configjs, mappingjs, args=args)
    anl.model = "CAR"

    # TODO: add parameters if needed (precomputed data) etc
    Qmodel = MHCMetNeoantigenQuality(alndir=alndir, iedbfasta=iedbfasta,
                                  ep_dist_model_name=args.ep_dist_model_name)

    anl.set_neantigen_quality_model(Qmodel)
    # set fitness components
    # TODO: default setting is that aggrfun is max, you can try other functions, for example sum

    def softmax(l, beta=1.0):
        exps = [math.exp(beta * x) for x in l]
        sum_exps = sum(exps)
        return [e / sum_exps for e in exps]

#    fitnessModelComp1 = ImmuneCloneFitness(aggrfun=softmax, beta=1.0)
    fitnessModelComp1 = ImmuneCloneFitness(aggrfun=max)
#    fitnessModelComp1 = ImmuneCloneFitness(aggrfun=sum)


#fitnessModelComp2 = DGCloneFitness()

    anl.set_fitness_model_component(fitnessModelComp1, "immune", 1)
    #anl.set_fitness_model_component(fitnessModelComp2, "dg", 1.-sigma)


    Utils.AGGR = "MAX"  # obsolete legacy of CancerIO, needed only for output, used in Utils.writeline

    # compute neoantigen qualities
    # TODO: adjust to your model parameters - ....
    anl.compute_neoantigen_sample_qualities(kdthr=args.kd_thr)
    # compute fitness of all clones
    anl.compute_node_fitness(recompute_components=True)

    # write neoantigens with their quality componenst and frequencies from the top tree
    anl.write_neoantigen_fitness(os.path.join(odir, "Neoantigen_qualities"),
                                 exclusive=True,
##                                 longitudinal=False,
                                 longitudinal=True,
                                 clonal=True)

    anl.write_mutations(os.path.join(odir, "Mutations"))
    anl.write_CCFs(os.path.join(odir, "Mutations"))

    otdir = os.path.join(odir, "Trees")
    if not os.path.exists(otdir):
        os.mkdir(otdir)
    for pat in anl.patients.values():
        pjson = pat.toJSON()
        with open(os.path.join(otdir, "trees_"+pat.name+".json"), 'w') as of:
            json.dump(pjson, of, indent=True)

    # survival analysis

    modelParamNames = ['tau']
    pof_surv = open(os.path.join(odir, "pvalues_survival.txt"), 'w')
    Utils.writelineHeader(pof_surv, modelParamNames=modelParamNames)

    quantile = 0.5

    #TODO: you can play with tau parameter values

    tau_values = np.arange(0.01, 10, 0.1)
    for tau in tau_values:
        res_surv = anl.classify_survival(beta=1., tau=tau, outdir=None, OS=True, PFS=False, quantile=quantile)
        modelParamValues = [tau]
        Utils.writeline(anl, "MHCMet", res_surv, modelParamValues, Neoantigen.WEPS,
                            "MHCMet", pof=pof_surv)
        anl.plot_survival(os.path.join(odir, "survival_plot_OS_q_"+str(quantile)+"_tau_"+str(tau)+".pdf"), OS=True, pval=res_surv["pval_OS"], quantile=quantile)
    pof_surv.close()

    # AUC/ROC analysis
    perform_AUC = True

    if perform_AUC:
        patient_class = {}
        for el in mappingjs:
            #TODO - check
            patient_class[el["name"]] = 2 if el["OS"] > 2 else 1

        pof_AUC = open(os.path.join(odir, "pvalues_AUC.txt"), 'w')
        Utils.writelineHeader_AUC(pof_AUC, modelParamNames=modelParamNames)

        for tau in tau_values:
            res_AUC = anl.classify_AUC(patient_class, beta=1, tau=tau, plot=True, ofile=os.path.join(odir, "ROC.pdf"))
            Utils.writeline_AUC(anl, "MHCMet", res_AUC, modelParamValues, Neoantigen.WEPS,
                                "MHCMet", pof=pof_AUC)
        pof_AUC.close()

    ### end of AUC analysis

    sample_statistics = anl.sample_statistics(kd_thr=args.kd_thr)
    fitness_statistics = anl.fitness_sample_statistics()
    sample_statistics.to_csv(os.path.join(odir, "sample_statistics.txt"), sep="\t", index=False)
    fitness_statistics.to_csv(os.path.join(odir, "fitness_sample_statistics.txt"), sep="\t", index=False)

    ntaus = [np.exp(pat.q) for pat in anl.patients.values()]
    ntaus.sort()
    plt.hist(ntaus,bins=np.arange(0,1.01,0.05))
    plt.savefig(os.path.join(odir, "ntau_hist.pdf"))
    plt.close()

    plt.scatter(range(len(ntaus)), ntaus)
    plt.savefig(os.path.join(odir, "ntau_all.pdf"))
    plt.close()

    avefit = list(fitness_statistics.ave_fitness)
    avefit.sort()
    plt.hist(avefit)
    plt.savefig(os.path.join(odir, "avefit_hist.pdf"))
    plt.close()

    plt.scatter(range(len(avefit)), avefit)
    plt.savefig(os.path.join(odir, "avefit_all.pdf"))
    plt.close()

