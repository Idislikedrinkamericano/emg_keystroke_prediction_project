# Final preparation status — December 4, 2026

Base snapshot: GitHub `main`, latest displayed commit `8497b6b` (downloaded after authorized login).

## Completed locally

- Condensed report from ten pages to five main-text pages plus one page of statements/references, using the official NeurIPS 2024 style.
- Added research-question contributions, the missing TDS parameter count (5,293,315), explicit metric-direction handling, and limitations that distinguish log checks from independent evaluation.
- Added contribution responsibilities using the user's corrected mapping: Xiaoding Shao roles 1/2; Hongnan Huang role 3; Yanran Lu role 4; Jing Li final preparation.
- Disclosed team-wide AI assistance without inventing a percentage or claiming completed human verification.
- Added runnable archived-result and model verification scripts with recorded outputs.
- Preserved original metrics and exported a separate standard reference-to-prediction CSV.
- Added final reproduction instructions and clarified external-checkpoint dependencies.

## Still requires team/external action

- Every author must review and understand the methods, code, results, and their actual contribution statement before submission. Additional AI product names used earlier should be added if different from ChatGPT/Codex.
- TDS checkpoint binaries are not present locally; their archive records point to a teammate's Windows/VM storage. Recurrent checkpoints are linked through Drive. Download access and fresh held-out inference have not been verified.
- This preparation record does not represent replacement of the shared Overleaf project or submission on Bruin Learn. Repository files are uploaded separately through the team GitHub account.

## Validation scope

The source checks passed for nested subsets with no held-out overlap, equality of manifests across protocols, twenty evaluation split records, and summary-to-source CER consistency. Synthetic CPU checks passed for three architectures, finite CTC losses/gradients, variable-length BiLSTM outputs, metric-direction behavior, and all 4,800 scheduler updates (maximum absolute LR difference about 2.17e-19).

No cloud VM, billing configuration, repository permission, or raw measurement was changed. No new experiment result was invented, and no raw-data inference run was claimed.
