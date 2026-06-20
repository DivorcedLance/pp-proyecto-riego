#pragma once
#include <cstdarg>
namespace Eloquent {
    namespace ML {
        namespace Port {
            class GBTree03 {
                public:
                    /**
                    * Predict class for features vector
                    */
                    float predict(float *x) {
                        if (x[9] <= -0.5173184126615524) {
                            if (x[8] <= -1.1731480360031128) {
                                return -1.4673942335349355f;
                            }

                            else {
                                if (x[14] <= -0.8701637387275696) {
                                    return -1.4673942335349353f;
                                }

                                else {
                                    return -1.4673942335349353f;
                                }
                            }
                        }

                        else {
                            if (x[11] <= 0.8746006786823273) {
                                if (x[11] <= 0.43947499990463257) {
                                    return 1.7659911437053468f;
                                }

                                else {
                                    return 0.8473086509864481f;
                                }
                            }

                            else {
                                if (x[3] <= 1.3921098709106445) {
                                    return -0.5162217147231163f;
                                }

                                else {
                                    return -1.4531273892508982f;
                                }
                            }
                        }
                    }

                protected:
                };
            }
        }
    }