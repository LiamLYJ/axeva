# Third-party sources

- The walking MJCF and 38 referenced STL meshes come from
  [Pollen Robotics microduck_rl](https://github.com/pollen-robotics/microduck_rl),
  source checkout `cb70b792312d559a4da09064d92009079671815f`.
  The XML was modified for Rescuer's motor placeholders and model name.
  The STL files are unmodified. The XML is Apache-2.0; the STL meshes are
  [CC BY-NC-SA 4.0](https://creativecommons.org/licenses/by-nc-sa/4.0/),
  as stated in the upstream [model license](https://github.com/pollen-robotics/microduck_rl/blob/develop/LICENSE-MODELS.md).
- The `1910_m6.json` parameters come from
  [LuwuDynamics xgoduck_rl](https://github.com/LuwuDynamics/xgoduck_rl),
  commit `326d77a1122870bdefa2c36403937502c958e69c`, Apache-2.0.
  The parameter file is unchanged; it is a public baseline, not a fit to this
  assembled robot. The Feetech goal-history reset adapter follows the
  [microduck-replica training integration](https://github.com/fanhao375/microduck-replica/tree/master/software/training).

The Apache-2.0 license text is in `third_party/LICENSE-APACHE-2.0.txt`.
