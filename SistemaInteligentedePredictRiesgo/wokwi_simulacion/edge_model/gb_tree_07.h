#pragma once
#include <cstdarg>
namespace Eloquent {
    namespace ML {
        namespace Port {
            class GBTree07 {
                public:
                    /**
                    * Predict class for features vector
                    */
                    float predict(float *x) {
                        if (x[4] <= -0.3936415761709213) {
                            if (x[14] <= -0.5668776333332062) {
                                return -1.298938077327308f;
                            }

                            else {
                                if (x[12] <= -0.740209311246872) {
                                    return -1.2989380773273085f;
                                }

                                else {
                                    return -1.2989380773273087f;
                                }
                            }
                        }

                        else {
                            if (x[3] <= 1.0232502818107605) {
                                if (x[11] <= 0.43947499990463257) {
                                    return 1.414617333891758f;
                                }

                                else {
                                    return 0.5992222993275824f;
                                }
                            }

                            else {
                                if (x[11] <= 1.428735077381134) {
                                    return -0.4870316189203812f;
                                }

                                else {
                                    return -1.2884110684933456f;
                                }
                            }
                        }
                    }

                protected:
                };
            }
        }
    }