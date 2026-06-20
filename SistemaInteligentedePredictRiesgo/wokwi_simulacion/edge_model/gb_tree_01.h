#pragma once
#include <cstdarg>
namespace Eloquent {
    namespace ML {
        namespace Port {
            class GBTree01 {
                public:
                    /**
                    * Predict class for features vector
                    */
                    float predict(float *x) {
                        if (x[9] <= -0.5173184126615524) {
                            if (x[14] <= -0.7233558595180511) {
                                return -1.6003135757993714f;
                            }

                            else {
                                if (x[14] <= -0.42559510469436646) {
                                    return -1.600313575799371f;
                                }

                                else {
                                    return -1.6003135757993714f;
                                }
                            }
                        }

                        else {
                            if (x[11] <= 0.8746006786823273) {
                                if (x[3] <= 0.3961888998746872) {
                                    return 2.1554841626179333f;
                                }

                                else {
                                    return 1.3847484745385563f;
                                }
                            }

                            else {
                                if (x[11] <= 1.4882394075393677) {
                                    return -0.6806023623102916f;
                                }

                                else {
                                    return -1.6003135757993712f;
                                }
                            }
                        }
                    }

                protected:
                };
            }
        }
    }