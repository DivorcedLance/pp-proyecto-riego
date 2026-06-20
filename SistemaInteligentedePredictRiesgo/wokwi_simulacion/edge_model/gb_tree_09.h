#pragma once
#include <cstdarg>
namespace Eloquent {
    namespace ML {
        namespace Port {
            class GBTree09 {
                public:
                    /**
                    * Predict class for features vector
                    */
                    float predict(float *x) {
                        if (x[9] <= -0.5173184126615524) {
                            if (x[14] <= -0.8132993280887604) {
                                if (x[11] <= -0.7163972854614258) {
                                    return -1.243414738383669f;
                                }

                                else {
                                    return -1.2434147383836684f;
                                }
                            }

                            else {
                                if (x[9] <= -1.1476303935050964) {
                                    return -1.243414738383669f;
                                }

                                else {
                                    return -1.2434147383836691f;
                                }
                            }
                        }

                        else {
                            if (x[3] <= 1.0601361989974976) {
                                if (x[11] <= 0.3078216016292572) {
                                    return 1.3229569112626924f;
                                }

                                else {
                                    return 0.6534684652943796f;
                                }
                            }

                            else {
                                if (x[3] <= 1.4289958477020264) {
                                    return -0.6039799949478298f;
                                }

                                else {
                                    return -1.2434147383836687f;
                                }
                            }
                        }
                    }

                protected:
                };
            }
        }
    }