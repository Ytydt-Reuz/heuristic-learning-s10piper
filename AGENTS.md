# Iterate on the simulation policy

1. Run `python -m train.verify` from the repository root.
2. Pick one motion group. Read its lesson in `configs/curriculum.json` and the
   corresponding controller in `s10/`.
3. Run the lesson headlessly. Record the observed motion and one proposed change in
   a new folder under `outputs/`. Keep the bundled model unchanged.
4. For numerical changes, edit a sweep in `configs/fit.json` or start from a separate
   parameter JSON. For a change to a movement rule, keep the code diff with the run.
   Keep world-state measurements inside the simulator and training feedback.
5. Run `python -m train.search GROUP --start configs/policy.json --out outputs/RUN`
   with the chosen group and a new run name. Inspect all candidates and use
   `python -m train.verify --run outputs/RUN` to check the saved choices.
6. Keep generated files local. Compare changes using the same simulation settings.
