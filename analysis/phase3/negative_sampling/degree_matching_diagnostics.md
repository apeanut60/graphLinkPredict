# Degree-matched negative sampling diagnostics

These diagnostics use only candidate structure. Model scores were not used to choose the matching rule.

## Facebook

                  isolate_any  isolate_both    prod_mean   ks_prod  wasserstein_prod  smd_prod  coverage
candidate_set                                                                                           
degree_corrected     0.000000      0.000000  3534.895716  0.137330       1268.337579 -0.138843       NaN
degree_matched       0.002312      0.000023  4352.993246  0.000408          2.455870 -0.000229       1.0
positive             0.002312      0.000023  4354.253015       NaN               NaN       NaN       NaN
standard             0.025385      0.000227   648.536967  0.507616       3705.716047 -0.902597       NaN

## LastFM

                  isolate_any  isolate_both   prod_mean   ks_prod  wasserstein_prod  smd_prod  coverage
candidate_set                                                                                          
degree_corrected     0.000000      0.000000  238.000288  0.138439         23.704567  0.033155       NaN
degree_matched       0.116864      0.003812  221.033729  0.000360          0.147860 -0.000008       1.0
positive             0.116864      0.003812  221.038907       NaN               NaN       NaN       NaN
standard             0.233082      0.013880   18.136570  0.499317        202.902337 -0.581123       NaN
