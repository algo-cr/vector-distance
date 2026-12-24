module VectorDistance
  # Base error class for `VectorDistance` state and operational failures, such as
  # invoking encoding, decoding, distance evaluation, or ADC table construction
  # on an untrained `ScalarQuantizer` or `ProductQuantizer`.
  #
  # Input validation errors (dimension mismatches, non-finite coordinates, empty
  # training sets, or invalid hyperparameters) raise `ArgumentError`.
  class Error < Exception
  end
end
