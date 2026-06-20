#pragma once
#include <cstdarg>
namespace Eloquent {
    namespace ML {
        namespace Port {
            class GBTree08 {
                public:
                    /**
                    * Predict class for features vector
                    */
                    float predict(float *x) {
                        if (x[9] <= -0.5173184126615524) {
                            return -1.2694334460763976f;
                        }

                        else {
                            if (x[3] <= 1.0601361989974976) {
                                if (x[11] <= 0.39484672248363495) {
                                    return 1.3576789632794832f;
                                }

                                else {
                                    return 0.6060861862627824f;
                                }
                            }

                            else {
                                if (x[3] <= 1.3921098709106445) {
                                    return -0.525602087870156f;
                                }

                                else {
                                    return -1.2573753357395454f;
                                }
                            }
                        }
                    }

                protected:
                };
            }
        }
    }