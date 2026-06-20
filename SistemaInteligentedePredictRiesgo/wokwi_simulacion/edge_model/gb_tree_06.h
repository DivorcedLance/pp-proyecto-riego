#pragma once
#include <cstdarg>
namespace Eloquent {
    namespace ML {
        namespace Port {
            class GBTree06 {
                public:
                    /**
                    * Predict class for features vector
                    */
                    float predict(float *x) {
                        if (x[9] <= -0.5173184126615524) {
                            if (x[14] <= -0.6069332659244537) {
                                return -1.3325671602872682f;
                            }

                            else {
                                if (x[8] <= -0.7190945744514465) {
                                    return -1.3325671602872677f;
                                }

                                else {
                                    return -1.3325671602872682f;
                                }
                            }
                        }

                        else {
                            if (x[3] <= 1.0601361989974976) {
                                if (x[12] <= -0.689834713935852) {
                                    return 0.9401206901005896f;
                                }

                                else {
                                    return 1.5332354306468299f;
                                }
                            }

                            else {
                                if (x[3] <= 1.3921098709106445) {
                                    return -0.5729337340733978f;
                                }

                                else {
                                    return -1.3219580173489343f;
                                }
                            }
                        }
                    }

                protected:
                };
            }
        }
    }