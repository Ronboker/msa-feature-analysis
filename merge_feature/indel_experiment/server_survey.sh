#!/bin/bash
# READ-ONLY survey of the lab server (only ls/find/head - nothing is created, changed or deleted there).
# Output is saved ON THE MAC: logs/server_survey.txt
# Needs the SSH master connection first (asks for the password once):
#   ssh -fN -o ControlMaster=yes -o ControlPersist=yes -o ControlPath=~/.ssh/cm_%r@%h_%p ronboker1@slurmlogin.tau.ac.il
cd "$(dirname "$0")"; mkdir -p logs
S="ssh -o BatchMode=yes -o ControlPath=$HOME/.ssh/cm_%r@%h_%p ronboker1@slurmlogin.tau.ac.il"
DS=/groups/pupko/kseniap/DataSets
{
echo "### 1. DataSets top level";                $S "ls -la $DS"
echo "### 2. OrthoMaM_v12a_new (2 levels)";      $S "find $DS/OrthoMaM_v12a_new -maxdepth 2 | head -60"
echo "### 3. one family folder (10077)";         $S "ls $DS/OrthoMaM_v12a_new/SIM_DISTANT/ALL_MSAs/10077/10077 | head -30; ls $DS/OrthoMaM_v12a_new/SIM_DISTANT | head -40"
echo "### 4. simulation inputs? (INDELible control / SpartaABC / IQ-TREE files)"
$S "find $DS/OrthoMaM_v12a_new -maxdepth 4 \( -iname '*control*' -o -iname '*indelible*' -o -iname '*sparta*' -o -iname '*.iqtree' -o -iname '*bestModel*' -o -iname '*.log' \) | head -40"
echo "### 5. SIM_RANDOM - what is it?";          $S "find $DS/OrthoMaM_v12a_new -maxdepth 2 -iname '*RANDOM*'; ls $DS/OrthoMaM_v12a_new/SIM_RANDOM 2>/dev/null | head -20"
echo "### 6. other simulation sets";             $S "for d in nuc_simulations w_sop_sims large_trees; do echo == \$d; ls $DS/\$d | head -15; done"
echo "### 7. BAliBASE raw MSAs - where?";         $S "find /groups/pupko/kseniap -maxdepth 4 -iname '*balibase*' 2>/dev/null | head -20; find /groups/pupko/kseniap -maxdepth 4 -iname 'BB[0-9]*' 2>/dev/null | head -5"
echo "### 8. alternative-MSA pipeline scripts?"; $S "find /groups/pupko/kseniap -maxdepth 3 \( -iname '*guidance*' -o -iname '*alternative*' -o -iname '*.sh' \) 2>/dev/null | head -30"
echo "### 9. GUIDANCE confidence-score files saved? (MAFFT/PRANK alternatives were made with GUIDANCE v3.1)"
$S "find $DS/OrthoMaM_v12a_new/SIM_DISTANT -maxdepth 6 \( -iname '*.scr' -o -iname '*res_pair*' -o -iname '*col_col*' -o -iname '*Guidance*' -o -iname '*GUIDANCE*' \) 2>/dev/null | head -30"
echo "### 10. what else is in one family folder (all levels, names only)"
$S "find $DS/OrthoMaM_v12a_new/SIM_DISTANT -maxdepth 4 -path '*10077*' -type d | head -30; find $DS/OrthoMaM_v12a_new/SIM_DISTANT -maxdepth 6 -path '*10077*' -type f | sed 's/[0-9]*\.fas$/N.fas/' | sort | uniq -c | sort -rn | head -40"
SD=$DS/OrthoMaM_v12a_new/SIM_DISTANT
echo "### 11. CONTROLS = INDELible control files? (first file, first 30 lines)"
$S "ls $SD/CONTROLS | wc -l; F=\$(find $SD/CONTROLS -maxdepth 2 -type f | head -1); echo \$F; head -30 \$F"
echo "### 12. sparta = SpartaABC parameters? (first file, first 15 lines)"
$S "ls $SD/sparta | head -5; F=\$(find $SD/sparta -maxdepth 3 -type f | head -1); echo \$F; head -15 \$F"
echo "### 13. branch-length sets _BL_2/4/8/16: families and aligners inside"
$S "for b in 2 4 8 16; do echo BL_\$b: \$(ls $SD/ALL_MSAs_BL_\$b 2>/dev/null | wc -l) families; done; FAM=\$(ls $SD/ALL_MSAs_BL_2 | head -1); echo family \$FAM; find $SD/ALL_MSAs_BL_2/\$FAM -type f | sed 's#.*/##; s/[0-9.#]*//g' | cut -c1-25 | sort | uniq -c | sort -rn | head"
echo "### 14. feature tables for the BL sets?"
$S "find $DS/OrthoMaM_v12a_new -maxdepth 3 \( -iname '*feature*' -o -iname '*BL_*csv' \) 2>/dev/null | head -20; ls $SD/new_features_Ron | head; head -1 $SD/features_w_predictions.csv | cut -c1-300"
} > logs/server_survey.txt 2>&1
echo "done -> logs/server_survey.txt"; wc -l logs/server_survey.txt
