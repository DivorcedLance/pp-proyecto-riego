#pragma once
#include <cstdarg>
namespace Eloquent {
    namespace ML {
        namespace Port {
            class GBTree00 {
                public:
                    /**
                    * Predict class for features vector
                    */
                    float predict(float *x) {
                        if (x[9] <= -0.5173184126615524) {
                            if (x[14] <= -0.7358981668949127) {
                                return -1.6870565978243741f;
                            }

                            else {
                                if (x[12] <= -0.23646316677331924) {
                                    return -1.6870565978243741f;
                                }

                                else {
                                    return -1.687056597824374f;
                                }
                            }
                        }

                        else {
                            if (x[3] <= 1.0232502818107605) {
                                if (x[12] <= -0.689834713935852) {
                                    return 1.5354384729340267f;
                                }

                                else {
                                    return 2.4130110901707043f;
                                }
                            }

                            else {
                                if (x[11] <= 1.4882394075393677) {
                                    return -0.6565230577942717f;
                                }

                                else {
                                    return -1.6870565978243741f;
                                }
                            }
                        }
                    }

                protected:
                };
            }
        }
    }