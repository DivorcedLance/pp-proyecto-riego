#pragma once
#include <cstdarg>
namespace Eloquent {
    namespace ML {
        namespace Port {
            class GBTree13 {
                public:
                    /**
                    * Predict class for features vector
                    */
                    float predict(float *x) {
                        if (x[4] <= -0.3936415761709213) {
                            return -1.1651986299294501f;
                        }

                        else {
                            if (x[11] <= 0.8746006786823273) {
                                if (x[11] <= 0.39484672248363495) {
                                    return 1.1632986259565103f;
                                }

                                else {
                                    return 0.4724376824340148f;
                                }
                            }

                            else {
                                if (x[3] <= 1.4289958477020264) {
                                    return -0.44174200286032755f;
                                }

                                else {
                                    return -1.1651818490927077f;
                                }
                            }
                        }
                    }

                protected:
                };
            }
        }
    }