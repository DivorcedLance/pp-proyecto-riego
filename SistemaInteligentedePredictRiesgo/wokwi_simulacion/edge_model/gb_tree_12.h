#pragma once
#include <cstdarg>
namespace Eloquent {
    namespace ML {
        namespace Port {
            class GBTree12 {
                public:
                    /**
                    * Predict class for features vector
                    */
                    float predict(float *x) {
                        if (x[4] <= -0.3936415761709213) {
                            if (x[6] <= -0.10391345992684364) {
                                return -1.1815760642680182f;
                            }

                            else {
                                if (x[8] <= 0.10109982639551163) {
                                    return -1.1815760642680184f;
                                }

                                else {
                                    return -1.1815760642680189f;
                                }
                            }
                        }

                        else {
                            if (x[3] <= 1.0232502818107605) {
                                if (x[3] <= 0.6912766098976135) {
                                    return 1.1939834095663366f;
                                }

                                else {
                                    return 0.45786128160247846f;
                                }
                            }

                            else {
                                if (x[11] <= 1.428735077381134) {
                                    return -0.450429517617691f;
                                }

                                else {
                                    return -1.1735570650290892f;
                                }
                            }
                        }
                    }

                protected:
                };
            }
        }
    }