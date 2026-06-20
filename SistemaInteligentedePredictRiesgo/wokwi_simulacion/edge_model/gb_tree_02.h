#pragma once
#include <cstdarg>
namespace Eloquent {
    namespace ML {
        namespace Port {
            class GBTree02 {
                public:
                    /**
                    * Predict class for features vector
                    */
                    float predict(float *x) {
                        if (x[9] <= -0.5173184126615524) {
                            return -1.5281746782235324f;
                        }

                        else {
                            if (x[3] <= 1.0232502818107605) {
                                if (x[12] <= -1.1432061791419983) {
                                    return 0.9340706296304316f;
                                }

                                else {
                                    return 1.9098681650661355f;
                                }
                            }

                            else {
                                if (x[11] <= 1.428735077381134) {
                                    return -0.6434345089019464f;
                                }

                                else {
                                    return -1.5173296736234139f;
                                }
                            }
                        }
                    }

                protected:
                };
            }
        }
    }