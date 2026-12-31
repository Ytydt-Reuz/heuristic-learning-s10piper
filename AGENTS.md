# Iterate on the simulation policy

1. Run `python -m train.verify` and `python -m train.replay` from the repository root.
2. Pick one motion group. Inspect its lesson, the relevant function in `s10/` and the
   recorded change in `trace/agent.jsonl`.
3. Run the lesson headlessly. Record the observed motion and one proposed change in
   a new folder under `outputs/`. Keep the bundled model and historical trace unchanged.
4. For a numerical change, edit the public sweep in `configs/fit.json` or use a
   separate parameter JSON. For a change to the movement rule, edit the corresponding
   function and keep its diff with the run. Keep world-state measurements inside the
   simulator and training feedback. Use the same lesson settings before and after.
5. Run `python -m train.search GROUP --start outputs/replay/policy.json --out outputs/RUN`
   with the chosen group and a new run name. Inspect rejected candidates as well as
   retained ones. Use `python -m train.verify --run outputs/RUN` to rebuild the choices.
6. Record the observation, changed parameter or function, selected candidate and any
   regression. Leave the generated trace, initializer and policy together in the run folder.
