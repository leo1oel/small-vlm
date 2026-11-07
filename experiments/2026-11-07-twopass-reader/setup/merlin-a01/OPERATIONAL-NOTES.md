# Operational notes

The byte-preserved adapter README says eight readers; the observed unchanged runtime
helper uses **16** read streams for its 8.32 GB archive. Model/evaluation caches use
eight. The shared staging lock serializes these phases, so the node-wide upper bound
is 16, within the user's 8–16 stream guidance. No running script was edited.
