#pragma once
#include <cstdarg>
namespace Eloquent {
    namespace ML {
        namespace Port {
            class GBTree10 {
                public:
                    /**
                    * Predict class for features vector
                    */
                    float predict(float *x) {
                        if (x[9] <= -0.5173184126615524) {
                            if (x[11] <= -0.8725962340831757) {
                                return -1.2203668266724252f;
                            }

                            else {
                                if (x[14] <= -0.7219957709312439) {
                                    return -1.2203668266724252f;
                                }

                                else {
                                    return -1.2203668266724252f;
                                }
                            }
                        }

                        else {
                            if (x[3] <= 1.0601361989974976) {
                                if (x[11] <= 0.43947499990463257) {
                                    return 1.2588345957412352f;
                                }

                                else {
                                    return 0.543040280372092f;
                                }
                            }

                            else {
                                if (x[11] <= 1.428735077381134) {
                                    return -0.4428628594588099f;
                                }

                                else {
                                    return -1.2074728786774194f;
                                }
                            }
                        }
                    }

                protected:
                };
            }
        }
    }