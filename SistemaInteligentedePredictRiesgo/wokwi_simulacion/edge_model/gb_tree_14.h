#pragma once
#include <cstdarg>
namespace Eloquent {
    namespace ML {
        namespace Port {
            class GBTree14 {
                public:
                    /**
                    * Predict class for features vector
                    */
                    float predict(float *x) {
                        if (x[9] <= -0.5173184126615524) {
                            return -1.150495423825696f;
                        }

                        else {
                            if (x[3] <= 1.0232502818107605) {
                                if (x[3] <= 0.6912766098976135) {
                                    return 1.1325591593623006f;
                                }

                                else {
                                    return 0.44664287878402087f;
                                }
                            }

                            else {
                                if (x[3] <= 1.3921098709106445) {
                                    return -0.43411588822191344f;
                                }

                                else {
                                    return -1.1363357823960325f;
                                }
                            }
                        }
                    }

                protected:
                };
            }
        }
    }