#pragma once
#include <cstdarg>
namespace Eloquent {
    namespace ML {
        namespace Port {
            class GBTree04 {
                public:
                    /**
                    * Predict class for features vector
                    */
                    float predict(float *x) {
                        if (x[9] <= -0.5173184126615524) {
                            return -1.4156242246988806f;
                        }

                        else {
                            if (x[11] <= 0.8746006786823273) {
                                if (x[11] <= 0.026663475204259157) {
                                    return 1.7095936490510482f;
                                }

                                else {
                                    return 1.0599586158837848f;
                                }
                            }

                            else {
                                if (x[3] <= 1.3921098709106445) {
                                    return -0.5440350796884175f;
                                }

                                else {
                                    return -1.402155594626102f;
                                }
                            }
                        }
                    }

                protected:
                };
            }
        }
    }